//! Shared helpers for Phase-1 ring operations (`pf_is_phase1_ring_pc`,
//! `lemma_pf_count_unarrived_flip`, `lemma_pf_wait_full_slot_lap`,
//! `lemma_pf_ring_advance_cons`, and `lemma_pf_ring_frame_acc_epi_ev`).
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_tma::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_frame::*;
pub use super::prefetch_step_ring_control::*;
pub use super::prefetch_step_ring_frame::*;
use super::prefetch_tiles::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Whether `pc` is one of the Phase-1 ring producer/consumer operations.
pub open spec fn pf_is_phase1_ring_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    let pr = plan.prod;
    ||| exists|s: int|
        0 <= s < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[s]).a_pc == pc
            || plan.pro_slots@[s].b_pc == pc || plan.pro_slots@[s].expect_pc == pc)
    ||| pc == pr.wait_empty_pc || pc == pr.a_pc || pc == pr.b_pc || pc == pr.expect_pc
    ||| pc == plan.wait_full_pc || pc == plan.arrive_empty_pc
}

/// A nonempty prefix of one turn includes the starting slot exactly once.
proof fn lemma_pf_lap_in_turn(k: nat, next: nat, stages: nat)
    requires
        stages >= 2,
        k < next <= k + stages,
    ensures
        pf_cons_laps_done(next, stages, k % stages) == k / stages + 1,
        next % stages == k % stages ==> next == k + stages,
{
    let q = k / stages;
    let r = k % stages;
    let end = r + next - k;
    lemma_fundamental_div_mod(k as int, stages as int);
    assert(k == q * stages + r) by (nonlinear_arith)
        requires
            k == stages * q + r,
    ;
    if end < stages {
        lemma_fundamental_div_mod_converse(next as int, stages as int, q as int, end);
    } else {
        assert(next == (q + 1) * stages + (end - stages)) by (nonlinear_arith)
            requires
                k == stages * q + r,
                end == r + next - k,
        ;
        lemma_fundamental_div_mod_converse(
            next as int,
            stages as int,
            (q + 1) as int,
            end - stages,
        );
    }
}

/// Prove that at `wait_full_pc`, slot `cons_k % stages` is already at lap `cons_k / stages`.
pub proof fn lemma_pf_wait_full_slot_lap(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_ctrl_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pre.threads[t].pc == plan.wait_full_pc,
    ensures
        g.ring.cons_k < pf_num_iters(se.rc.lay),
        g.th_iter[t] == g.ring.cons_k,
        g.ring.slots[(g.ring.cons_k % (se.rc.lay.stages as nat)) as int].lap == g.ring.cons_k / (
        se.rc.lay.stages as nat),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let stgs = se.rc.lay.stages as nat;
    let num_iters = pf_num_iters(se.rc.lay);
    assert(stgs >= 2 && se.contexts.len() > 0) by {
        reveal(PrefetchLayout::valid);
    }
    super::prefetch_step_pure::lemma_pf_compute_bounds(se, plan);
    let comp_hi = pf_comp_bounds(plan).1;
    reveal(pf_ctrl_inv);
    let ck = g.ring.cons_k;
    let si = ck % stgs;
    let lap = ck / stgs;
    assert(g.th_iter[t] == ck && ck < num_iters);
    let pc0 = pre.threads[0].pc;
    let sl = g.ring.slots[si as int];
    assert(g.ring.slots.len() == stgs) by {
        reveal(pf_ring_full_bars);
    }
    if pc0 < plan.loop_hdr_pc {
        assert(ck == 0);
        lemma_fundamental_div_mod_converse(0, stgs as int, 0, 0);
        assert(lap == 0 && si == 0);
        assert(sl.lap <= pf_cons_laps_done(0, stgs, 0)) by {
            reveal(pf_ring_full_bars);
        }
    } else {
        assert(pc0 < plan.loop_exit_pc);
        let k_next = pf_prod_k_next(plan, g, pre);
        assert(ck < k_next && k_next <= ck + stgs && (k_next == ck + stgs ==> pc0
            > plan.prod.expect_pc)) by {
            if pc0 > comp_hi {
                assert(g.th_iter[0] == (ck - 1) as nat && pc0 > plan.prod.expect_pc);
            } else {
                assert(g.th_iter[0] == ck);
            }
        }
        lemma_pf_lap_in_turn(ck, k_next, stgs);
        if k_next < num_iters && si == k_next % stgs {
            assert(pc0 > plan.prod.expect_pc);
        }
        assert(sl.lap == lap);
    }
}

/// Track the bytes and clocks changed by `record_smem_reads_rows`.
proof fn lemma_record_smem_reads_lookup(
    prev: Map<int, Map<nat, nat>>,
    rows: Set<int>,
    clk: nat,
    a: int,
)
    ensures
        ({
            let m = record_smem_reads_rows(prev, rows, 0nat, clk);
            let touched = byte_in_rows16(rows, a);
            &&& (!touched ==> m.get(a) == prev.get(a))
            &&& (m.dom().contains(a) ==> forall|u: nat| #[trigger]
                m[a].dom().contains(u) ==> if u == 0nat && touched {
                    m[a][u] == clk
                } else {
                    prev.dom().contains(a) && prev[a].dom().contains(u) && m[a][u] == prev[a][u]
                })
        }),
{
    let m = record_smem_reads_rows(prev, rows, 0nat, clk);
    if !byte_in_rows16(rows, a) {
        if prev.dom().contains(a) {
            assert(m.dom().contains(a) && m[a] == prev[a]);
        } else {
            assert(!m.dom().contains(a));
        }
    }
}

/// Advance `g.ring` consumer cursor `cons_k -> cons_k + 1` at `wgmma_wait_pc` / `mma_sites[31].pc`.
pub proof fn lemma_pf_ring_advance_cons(
    rc: PfRingCtx,
    rs: PfRingState,
    sp: PfStepPair,
    rows: Set<int>,
    has_reads: bool,
) -> (rs2: PfRingState)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(sp.pre, rc.lay.num_threads as nat),
        cta_state_shapes(sp.post, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, sp.pre),
        rs.cons_k < pf_num_iters(rc.lay) && rs.cur_waited_full && rs.rem_arrive == 0,
        rs.cur_reading ==> rs.cur_read_vc <= sp.post.vclock[0][0],
        ({
            let stgs = rc.lay.stages as nat;
            let s_cur = rs.cons_k % stgs;
            let lap_cur = rs.cons_k / stgs;
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, s_cur);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, s_cur);
            &&& rs.slots[s_cur as int].lap == lap_cur
            &&& pf_slot_done(rs.slots[s_cur as int])
            &&& (!has_reads ==> sp.post.smem_last_reads == sp.pre.smem_last_reads)
            &&& (has_reads ==> sp.post.smem_last_reads == record_smem_reads_rows(
                sp.pre.smem_last_reads,
                rows,
                0nat,
                sp.post.vclock[0][0],
            ) && (forall|r: int| #[trigger]
                rows.contains(r) ==> (sa <= r && r + 16 <= sa + rc.lay.a_bytes) || (sb <= r && r
                    + 16 <= sb + rc.lay.b_bytes)))
        }),
        sp.post.barriers == sp.pre.barriers && sp.post.barrier_init_owner
            == sp.pre.barrier_init_owner && sp.post.barrier_released == sp.pre.barrier_released
            && sp.post.barrier_release_clock == sp.pre.barrier_release_clock
            && sp.post.barrier_phase_vclock == sp.pre.barrier_phase_vclock
            && sp.post.barrier_phase_tma == sp.pre.barrier_phase_tma && sp.post.pending_loads
            == sp.pre.pending_loads && sp.post.global_ideal == sp.pre.global_ideal && sp.post.smem
            == sp.pre.smem && sp.post.smem_ideal == sp.pre.smem_ideal && sp.post.smem_tma_sync
            == sp.pre.smem_tma_sync && sp.post.smem_last_write == sp.pre.smem_last_write
            && sp.post.smem_unpublished_generic == sp.pre.smem_unpublished_generic,
        forall|u: int, r: int|
            0 <= u < rc.lay.num_threads as nat && 0 <= r < rc.lay.num_threads as nat
                ==> sp.post.vclock[u][r] >= sp.pre.vclock[u][r],
        forall|u: int, mb: int, ep: nat|
            0 <= u < rc.lay.num_threads as nat && tma_has_acquired(sp.pre.tma_acquired[u], mb, ep)
                ==> tma_has_acquired(sp.post.tma_acquired[u], mb, ep),
    ensures
        rs2 == (PfRingState {
            cons_k: rs.cons_k + 1,
            cur_waited_full: false,
            cur_reading: false,
            cur_read_vc: 0nat,
            rem_arrive: rc.lay.num_threads as nat,
            prev_end_vc: Seq::new(rc.lay.num_threads as nat, |u: int| sp.post.vclock[u][u]),
            ..rs
        }),
        pf_ring_inv(rc, rs2, sp.post),
{
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    assert(stgs >= 2 && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    let s_cur = rs.cons_k % stgs;
    let lap_cur = rs.cons_k / stgs;
    let rs2 = PfRingState {
        cons_k: rs.cons_k + 1,
        cur_waited_full: false,
        cur_reading: false,
        cur_read_vc: 0nat,
        rem_arrive: n,
        prev_end_vc: Seq::new(n, |u: int| sp.post.vclock[u][u]),
        ..rs
    };
    assert(pf_ring_bar_vis(rc, rs2, sp.post)) by {
        reveal(pf_ring_bar_vis);
        assert forall|t: int, si: nat| 0 <= t < n && si < stgs implies barrier_visible_to(
            sp.post,
            t,
            pf_full_bar(&rc.l, rc.place, rc.lay, si),
        ) && barrier_visible_to(sp.post, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si)) by {
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
            let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            assert(barrier_visible_to(sp.pre, t, mf) && barrier_visible_to(sp.pre, t, me));
            let of = sp.pre.barrier_init_owner[mf] as int;
            let oe = sp.pre.barrier_init_owner[me] as int;
            assert(sp.post.vclock[t][of] >= sp.pre.vclock[t][of] && sp.post.vclock[t][oe]
                >= sp.pre.vclock[t][oe]);
        }
        if rc.lay.is_tma_epi() {
            let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
            assert forall|t: int| 0 <= t < n implies #[trigger] barrier_visible_to(
                sp.post,
                t,
                eb,
            ) by {
                assert(barrier_visible_to(sp.pre, t, eb));
                let oe = sp.pre.barrier_init_owner[eb] as int;
                assert(sp.post.vclock[t][oe] >= sp.pre.vclock[t][oe]);
            }
        }
    }
    assert(pf_ring_full_bars(rc, rs2, sp.post)) by {
        reveal(pf_ring_full_bars);
        assert forall|si: nat| si < stgs implies pf_cons_laps_done(rs2.cons_k, stgs, si)
            == pf_cons_laps_done(rs.cons_k, stgs, si) + (if si == s_cur {
            1nat
        } else {
            0nat
        }) by {
            lemma_pf_cons_laps_done_step(rs.cons_k, stgs, si);
        }
    }
    assert(pf_ring_empty_bars(rc, rs2, sp.post)) by {
        reveal(pf_ring_empty_bars);
        let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, s_cur);
        assert(sp.pre.barriers[mb].observed && sp.pre.barriers[mb].generation == lap_cur
            && sp.pre.barriers[mb].pending == n);
        assert forall|si: nat| si < stgs implies pf_cons_laps_done(rs2.cons_k, stgs, si)
            == pf_cons_laps_done(rs.cons_k, stgs, si) + (if si == s_cur {
            1nat
        } else {
            0nat
        }) by {
            lemma_pf_cons_laps_done_step(rs.cons_k, stgs, si);
        }
    }
    assert(pf_ring_slots_tiles(rc, rs2, sp.post)) by {
        reveal(pf_ring_slots_tiles);
        let tc = PfTileCtx {
            s: rc.s,
            l: rc.l,
            inp: rc.inp,
            place: rc.place,
            ctx0: rc.ctx0,
            lay: rc.lay,
        };
        assert forall|si: nat|
            #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, si)]
            #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, si)]
            #![trigger rs2.slots[si as int]]
            si < stgs implies {
            let sl = rs2.slots[si as int];
            let k_tile = sl.lap * stgs + si;
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
            &&& (sl.active && sl.a_st == 2 ==> pf_tile_a_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k_tile,
                sp.post,
            ))
            &&& (sl.active && sl.b_st == 2 ==> pf_tile_b_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k_tile,
                sp.post,
            ))
            &&& (sl.waited_empty && (!sl.active || sl.a_st == 0) ==> forall|a: int|
                sa <= a < sa + (rc.lay.a_bytes as int) ==> #[trigger] smem_byte_writable(
                    sp.post.vclock[0],
                    sp.post.tma_acquired[0],
                    sp.post,
                    a,
                    true,
                ))
            &&& (sl.waited_empty && (!sl.active || sl.b_st == 0) ==> forall|a: int|
                sb <= a < sb + (rc.lay.b_bytes as int) ==> #[trigger] smem_byte_writable(
                    sp.post.vclock[0],
                    sp.post.tma_acquired[0],
                    sp.post,
                    a,
                    true,
                ))
        } by {
            let sl = rs.slots[si as int];
            lemma_pf_tiles_eq_smem(tc, sl.lap * stgs + si, sp.pre, sp.post);
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
            if sl.waited_empty && (!sl.active || sl.a_st == 0) {
                assert(si != s_cur);
                lemma_pf_slot_spans_disjoint(rc, si, false, s_cur, false);
                lemma_pf_slot_spans_disjoint(rc, si, false, s_cur, true);
                assert forall|a: int|
                    sa <= a < sa + (rc.lay.a_bytes as int) implies #[trigger] smem_byte_writable(
                    sp.post.vclock[0],
                    sp.post.tma_acquired[0],
                    sp.post,
                    a,
                    true,
                ) by {
                    assert(smem_byte_writable(
                        sp.pre.vclock[0],
                        sp.pre.tma_acquired[0],
                        sp.pre,
                        a,
                        true,
                    ));
                    if has_reads {
                        lemma_record_smem_reads_lookup(
                            sp.pre.smem_last_reads,
                            rows,
                            sp.post.vclock[0][0],
                            a,
                        );
                    }
                }
            }
            if sl.waited_empty && (!sl.active || sl.b_st == 0) {
                assert(si != s_cur);
                lemma_pf_slot_spans_disjoint(rc, si, true, s_cur, false);
                lemma_pf_slot_spans_disjoint(rc, si, true, s_cur, true);
                assert forall|a: int|
                    sb <= a < sb + (rc.lay.b_bytes as int) implies #[trigger] smem_byte_writable(
                    sp.post.vclock[0],
                    sp.post.tma_acquired[0],
                    sp.post,
                    a,
                    true,
                ) by {
                    assert(smem_byte_writable(
                        sp.pre.vclock[0],
                        sp.pre.tma_acquired[0],
                        sp.pre,
                        a,
                        true,
                    ));
                    if has_reads {
                        lemma_record_smem_reads_lookup(
                            sp.pre.smem_last_reads,
                            rows,
                            sp.post.vclock[0][0],
                            a,
                        );
                    }
                }
            }
        }
    }
    assert(pf_ring_slot_tracking(rc, rs2, sp.post)) by {
        reveal(pf_ring_slot_tracking);
        assert forall|si: nat, a: int|
            #![trigger sp.post.smem_tma_sync.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
            #![trigger sp.post.smem_last_reads.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
            #![trigger sp.post.smem_last_write.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
            #![trigger sp.post.smem_unpublished_generic.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
            si < stgs && (pf_slot_a(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_a(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ) + (rc.lay.a_bytes as int) || pf_slot_b(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_b(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ) + (rc.lay.b_bytes as int)) implies {
            let sl = rs2.slots[si as int];
            let done_c = pf_cons_laps_done(rs2.cons_k, stgs, si);
            let in_a = pf_slot_a(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_a(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ) + (rc.lay.a_bytes as int);
            let cur_loaded = sl.active && ((in_a && sl.a_st == 2) || (!in_a && sl.b_st == 2));
            &&& !sp.post.smem_last_write.dom().contains(a)
            &&& !sp.post.smem_unpublished_generic.dom().contains(a)
            &&& (sl.lap == 0 && !cur_loaded ==> !sp.post.smem_last_reads.dom().contains(a))
            &&& (cur_loaded && sl.lap == done_c ==> !sp.post.smem_last_reads.dom().contains(a))
            &&& (sp.post.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
                sp.post.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if si == s_cur {
                    sp.post.smem_last_reads[a][r] <= rs2.prev_end_vc[r as int]
                } else {
                    done_c > 0 && sp.post.smem_last_reads[a][r] <= sp.post.barrier_phase_vclock[(
                        pf_empty_bar(&rc.l, rc.place, rc.lay, si),
                        (done_c - 1) as nat,
                    )][r as int]
                })
        } by {
            lemma_pf_cons_laps_done_step(rs.cons_k, stgs, si);
            if has_reads {
                lemma_record_smem_reads_lookup(
                    sp.pre.smem_last_reads,
                    rows,
                    sp.post.vclock[0][0],
                    a,
                );
            }
            if si != s_cur {
                lemma_pf_slot_spans_disjoint(rc, si, false, s_cur, false);
                lemma_pf_slot_spans_disjoint(rc, si, false, s_cur, true);
                lemma_pf_slot_spans_disjoint(rc, si, true, s_cur, false);
                lemma_pf_slot_spans_disjoint(rc, si, true, s_cur, true);
                assert(has_reads ==> !byte_in_rows16(rows, a));
                assert(sp.post.smem_last_reads.get(a) == sp.pre.smem_last_reads.get(a));
            } else {
                assert(pf_cons_laps_done(rs2.cons_k, stgs, si) == lap_cur + 1);
            }
        }
    }
    rs2
}

} // verus!
