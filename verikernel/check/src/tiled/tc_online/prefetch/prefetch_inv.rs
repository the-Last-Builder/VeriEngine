//! CTA ghost state, numerical accuracy, control flow, and symbolic register agreement.
pub use super::prefetch_inv_defs::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::cta_family::*;
use crate::tiled::pipeline::cta_common::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ideal::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::Shape;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use vstd::prelude::*;

verus! {

/// Complete CTA ghost state across Phase 0 (`init`..`BarSync`) and Phase 1
/// (prologue, prefetched K-loop, compute body, and TMA/scalar epilogue).
pub ghost struct PrefetchGhost {
    pub phase: nat,
    pub ring: PfRingState,
    pub th_iter: Seq<nat>,
    pub th_wf_passed: Seq<bool>,
    pub th_ew_passed: Seq<bool>,
    pub acc_steps: Seq<nat>,
    pub acc_words: Seq<Seq<int>>,
    pub acc_ideals: Seq<Seq<Cut>>,
    pub epi_st_done: Seq<nat>,
    pub epi_fenced: Seq<bool>,
    pub epi_stores_issued: nat,
    pub epi_committed: bool,
    pub epi_waited: bool,
    pub epi_store_retired: Seq<bool>,
    pub epi_store_ev_base: Seq<nat>,
    pub scalar_stored: Seq<nat>,
    pub scalar_ev_idx: Seq<Seq<int>>,
}

/// Initial ghost state at CTA entry (`pc == 0`, before `BarSync`).
pub open spec fn pf_init_ghost(lay: PrefetchLayout) -> PrefetchGhost {
    let n = lay.num_threads as nat;
    let na = lay.num_acc();
    let nb = lay.n_blks as nat;
    PrefetchGhost {
        phase: 0nat,
        ring: pf_ring_init_state(lay),
        th_iter: Seq::new(n, |_t: int| 0nat),
        th_wf_passed: Seq::new(n, |_t: int| false),
        th_ew_passed: Seq::new(n, |_t: int| false),
        acc_steps: Seq::new(na, |_a: int| 0nat),
        acc_words: Seq::new(n, |_t: int| Seq::new(na, |_a: int| 0int)),
        acc_ideals: Seq::new(n, |_t: int| Seq::new(na, |_a: int| Cut::point(0real))),
        epi_st_done: Seq::new(4nat, |_g: int| 0nat),
        epi_fenced: Seq::new(n, |_t: int| false),
        epi_stores_issued: 0nat,
        epi_committed: false,
        epi_waited: false,
        epi_store_retired: Seq::new(nb, |_b: int| false),
        epi_store_ev_base: Seq::new(nb, |_b: int| 0nat),
        scalar_stored: Seq::new(n, |_t: int| 0nat),
        scalar_ev_idx: Seq::new(n, |_t: int| Seq::new(32nat, |_k: int| 0int)),
    }
}

/// Global byte address of output cell `(r, c)`.
pub open spec fn pf_out_cell_addr(rc: PfRingCtx, r: int, c: int) -> int {
    cell_address(&rc.s, &rc.inp, rc.ctx0, rc.lay.out_buf, seq![r, c])
}

/// Numerical and ideal accuracy invariant on value `(w, cut)` for `(t, ai)` after `st_cnt` K-steps.
#[verifier::opaque]
pub open spec fn pf_acc_val_ok(
    rc: PfRingCtx,
    plan: &PrefetchPlan,
    st_cnt: nat,
    t: int,
    ai: int,
    w: int,
    cut: Cut,
) -> bool {
    let (row, col) = pf_out_coord(rc.lay, rc.ctx0, t, ai as nat);
    let exact_r = contraction_exact_real(
        &rc.inp,
        rc.lay.lhs_buf as int,
        rc.lay.rhs_buf as int,
        seq![],
        row,
        col,
        16 * st_cnt,
    );
    &&& st_cnt <= plan.err.steps_max as nat
    &&& 0 <= w < 4294967296 && Storage::F32.finite(w)
    &&& cut == Cut::point(exact_r)
    &&& abs(exact_r) <= (st_cnt as real) * real_dy(plan.err.block_mag)
    &&& abs(Storage::F32.decode(w) - exact_r) <= (st_cnt as real) * real_dy(plan.err.eps_step)
}

/// Symbolic evaluation context for thread `t` under ghost state `g`.
pub open spec fn pf_eval_ctx(rc: PfRingCtx, g: PrefetchGhost, t: int) -> PfEvalCtx {
    PfEvalCtx {
        stages: rc.lay.stages as nat,
        iter: g.th_iter[t],
        k_limit: rc.lay.k_val as nat,
        acc_words: g.acc_words[t],
        acc_ideals: g.acc_ideals[t],
        acc_has_override: Seq::new(g.acc_steps.len(), |ai: int| g.acc_steps[ai] > 0),
    }
}

/// Output cell numerical & ideal validity matching `lemma_cta_family_to_obligations`.
#[verifier::opaque]
pub open spec fn pf_out_cell_ok(rc: PfRingCtx, pos: Shape, bytes: Seq<int>, ideal: Cut) -> bool {
    let bits = le_bytes_to_bits(bytes);
    let ref_v = eval_expr(&rc.s, &rc.inp, pos, Seq::empty(), &rc.s.math.outputs@[0].body);
    &&& bytes.len() == 2 && 0 <= bytes[0] < 256 && 0 <= bytes[1] < 256
    &&& Storage::Bf16.finite(bits)
    &&& (!rc.s.numerics.require_finite || reference_finite_storable(Storage::Bf16, ref_v))
    &&& match resolved_policy(&rc.s, rc.lay.out_buf as int) {
        Some(pol) => value_within(&pol, Storage::Bf16.decode(bits), ref_v),
        None => false,
    }
    &&& quantity::agrees(ref_v, Some(ideal))
}

/// Expected initial-barrier address & count for `PfInitSite`.
pub open spec fn pf_init_site_addr(rc: PfRingCtx, it: PfInitSite) -> int {
    if it.is_epi {
        pf_epi_bar(&rc.l, rc.place, rc.lay)
    } else if it.is_full {
        pf_full_bar(&rc.l, rc.place, rc.lay, it.slot as nat)
    } else {
        pf_empty_bar(&rc.l, rc.place, rc.lay, it.slot as nat)
    }
}

pub open spec fn pf_init_site_exp(lay: PrefetchLayout, it: PfInitSite) -> nat {
    if it.is_epi {
        lay.num_threads as nat
    } else if it.is_full {
        1nat
    } else {
        lay.num_threads as nat
    }
}

/// Compute-zone PC bounds `(comp_lo, comp_hi)` for either Hopper WGMMA or Blackwell MMA.
pub open spec fn pf_comp_bounds(plan: &PrefetchPlan) -> (usize, usize) {
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { wgmma_fence_pc, wgmma_wait_pc, .. } => {
            (wgmma_fence_pc, wgmma_wait_pc)
        },
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            (ld_sites@[0].pc, mma_sites@[31].pc)
        },
    }
}

/// Whether two PCs lie in the same collective-sync compute segment (all threads step
/// together across every collective site, while pure single-thread lines may interleave).
pub open spec fn pf_same_comp_segment(plan: &PrefetchPlan, pc1: nat, pc2: nat) -> bool {
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            wgmma_fence_pc,
            issue_pcs,
            wgmma_commit_pc,
            wgmma_wait_pc,
            ..
        } => {
            &&& (pc1 > wgmma_fence_pc) == (pc2 > wgmma_fence_pc)
            &&& (forall|ks: int|
                0 <= ks < 4 ==> (pc1 > #[trigger] issue_pcs@[ks]) == (pc2 > issue_pcs@[ks]))
            &&& (pc1 > wgmma_commit_pc) == (pc2 > wgmma_commit_pc)
            &&& (pc1 > wgmma_wait_pc) == (pc2 > wgmma_wait_pc)
        },
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            &&& (forall|i: int|
                0 <= i < 16 ==> (pc1 > (#[trigger] ld_sites@[i]).pc) == (pc2 > ld_sites@[i].pc))
            &&& (forall|i: int|
                0 <= i < 32 ==> (pc1 > (#[trigger] mma_sites@[i]).pc) == (pc2 > mma_sites@[i].pc))
        },
    }
}

/// Exact warp / warpgroup branch history produced solely by `loop_br_pc`
/// (`BranchIf { negated: true }` takes `false` on loop entry and `true` on loop exit).
pub open spec fn pf_loop_hist(loop_br_pc: nat, it: nat, in_body: bool, exited: bool) -> Seq<
    (nat, bool),
> {
    let prefix = Seq::new(it, |_k: int| (loop_br_pc, false));
    if exited {
        prefix.push((loop_br_pc, true))
    } else if in_body {
        prefix.push((loop_br_pc, false))
    } else {
        prefix
    }
}

/// Whether thread `u` still owes an `MbarrierArrive(empty[s_prev])` for `cons_k - 1`.
pub open spec fn pf_th_needs_arrive(
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
    u: int,
) -> bool {
    let (_, comp_hi) = pf_comp_bounds(plan);
    g.ring.cons_k > 0 && g.th_iter[u] == (g.ring.cons_k - 1) as nat && comp_hi < st.threads[u].pc
        <= plan.arrive_empty_pc
}

/// (1) Control-flow, phase, ring, slot progress, branch-history, and cursor invariant.
#[verifier::opaque]
pub open spec fn pf_ctrl_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let num_iters = pf_num_iters(rc.lay);
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    &&& cta_state_shapes(st, n)
    &&& cta_threads_well_formed(st)
    &&& g.phase <= 1
    &&& g.th_iter.len() == n && g.th_wf_passed.len() == n && g.th_ew_passed.len() == n
    &&& (forall|t: int|
        0 <= t < n ==> {
            let pc = (#[trigger] st.threads[t]).pc;
            &&& pc <= plan.ret_pc && g.th_iter[t] <= num_iters
            &&& st.block_branch_history[t] == Seq::<(nat, bool)>::empty()
            &&& st.warp_branch_history[t] == if branch_controls_scope(
                se.lines,
                plan.loop_br_pc as int,
                CollectiveScope::Warp,
            ) {
                pf_loop_hist(
                    plan.loop_br_pc as nat,
                    g.th_iter[t],
                    plan.loop_br_pc < pc <= plan.loop_back_pc,
                    pc >= plan.loop_exit_pc,
                )
            } else {
                Seq::<(nat, bool)>::empty()
            }
            &&& st.wg_branch_history[t] == if branch_controls_scope(
                se.lines,
                plan.loop_br_pc as int,
                CollectiveScope::Warpgroup,
            ) {
                pf_loop_hist(
                    plan.loop_br_pc as nat,
                    g.th_iter[t],
                    plan.loop_br_pc < pc <= plan.loop_back_pc,
                    pc >= plan.loop_exit_pc,
                )
            } else {
                Seq::<(nat, bool)>::empty()
            }
        })
    &&& (forall|t: int, a: int|
        0 <= t < n && (forall|r: int, c: int|
            0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n ==> {
                let ga = #[trigger] pf_out_cell_addr(
                    rc,
                    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
                );
                a != ga && a != ga + 1
            }) ==> (#[trigger] st.threads[t].mem.get(a)) == rc.mem.get(a))
    &&& if g.phase == 0 {
        &&& g.ring.cons_k == 0
        &&& st.pending_loads.len() == 0 && st.pending_stores.len() == 0 && st.pending_wgmmas.len()
            == 0
        &&& st.smem == Map::<int, int>::empty()
        &&& st.smem_last_write == Map::<int, (nat, nat)>::empty()
        &&& st.smem_last_reads == Map::<int, Map<nat, nat>>::empty()
        &&& st.smem_tma_sync == Map::<int, (int, nat)>::empty()
        &&& st.smem_unpublished_generic == Map::<int, nat>::empty()
        &&& st.barrier_phase_vclock == Map::<(int, nat), Seq<nat>>::empty()
        &&& st.barrier_phase_tma == Map::<(int, nat), Map<int, nat>>::empty()
        &&& st.next_bulk_group == Map::<nat, nat>::empty()
        &&& (forall|t: int|
            0 <= t < n ==> {
                let pc = (#[trigger] st.threads[t]).pc;
                &&& pc <= plan.barsync_pc && g.th_iter[t] == 0 && st.bar_epoch[t] == 0
                &&& st.consumer_cursor[t] == Map::<int, nat>::empty()
                &&& !g.th_wf_passed[t] && !g.th_ew_passed[t]
                &&& (t > 0 ==> pc <= plan.init_br_pc || pc >= plan.init_join_pc)
            })
        &&& (forall|addr: int| #[trigger]
            st.barriers.dom().contains(addr) <==> exists|i: int|
                0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc < st.threads[0].pc && addr
                    == pf_init_site_addr(rc, plan.init_sites@[i]))
        &&& (forall|i: int|
            0 <= i < plan.init_sites@.len() && plan.init_sites@[i].pc < st.threads[0].pc ==> {
                let it = #[trigger] plan.init_sites@[i];
                let mb = pf_init_site_addr(rc, it);
                &&& st.barriers[mb] == phase::start(mb, pf_init_site_exp(rc.lay, it))
                &&& st.barrier_init_owner.dom().contains(mb) && st.barrier_init_owner[mb] == 0
                &&& st.barrier_released.dom().contains(mb)
                &&& st.barrier_released[mb] == (st.threads[0].pc > plan.init_fence_pc)
                &&& (st.threads[0].pc > plan.init_fence_pc
                    ==> st.barrier_release_clock.dom().contains(mb) && st.barrier_release_clock[mb]
                    <= st.vclock[0][0])
            })
    } else {
        &&& pf_ring_inv(rc, g.ring, st)
        &&& pf_slots_match_pc0(plan, g, st)
        &&& g.ring.cons_k <= num_iters
        &&& g.ring.rem_arrive == if g.ring.cons_k > 0 {
            count_unarrived(Seq::new(n, |u: int| !pf_th_needs_arrive(plan, g, st, u)), n)
        } else {
            0nat
        }
        &&& (g.ring.cons_k > 0 ==> {
            let s_prev = ((g.ring.cons_k - 1) as nat) % stgs;
            let lap_prev = ((g.ring.cons_k - 1) as nat) / stgs;
            let mb_f = pf_full_bar(&rc.l, rc.place, rc.lay, s_prev);
            let mb_e = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
            forall|u: int|
                0 <= u < n ==> if pf_th_needs_arrive(plan, g, st, u) {
                    tma_has_acquired(st.tma_acquired[u], mb_f, lap_prev) && st.vclock[u][u]
                        >= g.ring.prev_end_vc[u]
                } else {
                    st.barrier_phase_vclock.dom().contains((mb_e, lap_prev))
                        && st.barrier_phase_vclock[(mb_e, lap_prev)][u] >= g.ring.prev_end_vc[u]
                }
        })
        &&& (g.ring.cur_waited_full <==> exists|u: int|
            0 <= u < n && g.th_iter[u] == g.ring.cons_k && ((st.threads[u].pc == plan.wait_full_pc
                + 1 && g.th_wf_passed[u]) || plan.wait_full_pc + 1 < st.threads[u].pc))
        &&& (st.threads[0].pc == plan.prod.wait_empty_pc + 1 ==> {
            let k_next = pf_prod_k_next(plan, g, st);
            let si = k_next % stgs;
            let plap = k_next / stgs;
            let sl = g.ring.slots[si as int];
            let passed = if plap == 0 {
                sl.waited_empty
            } else {
                !sl.active
            };
            spec_current_p(st.threads[0], plan.prod.wait_empty_pred) == Ok(passed)
        })
        &&& (plan.prod.inner_br_pc < st.threads[0].pc < plan.prod.inner_join_pc ==> (stgs
            - 1) as nat + g.th_iter[0] < num_iters)
        &&& (forall|t: int|
            0 <= t < n ==> {
                let pc = (#[trigger] st.threads[t]).pc;
                &&& plan.barsync_pc < pc <= plan.ret_pc
                &&& (t > 0 ==> !(plan.pro_br_pc < pc < plan.pro_join_pc))
                &&& (t > 0 ==> !(plan.prod.outer_br_pc < pc < plan.prod.outer_join_pc))
                &&& (pc < plan.loop_hdr_pc ==> g.th_iter[t] == 0 && g.ring.cons_k == 0)
                &&& (plan.loop_br_pc < pc <= plan.loop_back_pc ==> g.th_iter[t] < num_iters)
                &&& (pc >= plan.loop_exit_pc ==> g.th_iter[t] == num_iters && g.ring.cons_k
                    == num_iters)
                &&& (plan.loop_hdr_pc <= pc <= plan.loop_back_pc ==> {
                    if pc > comp_hi {
                        g.ring.cons_k > 0 && g.th_iter[t] == (g.ring.cons_k - 1) as nat
                    } else {
                        g.th_iter[t] == g.ring.cons_k && g.ring.cons_k <= num_iters
                    }
                })
                &&& (comp_lo < pc <= comp_hi ==> forall|u: int|
                    0 <= u < n ==> g.th_iter[u] == g.ring.cons_k && comp_lo < (
                    #[trigger] st.threads[u]).pc <= comp_hi && pf_same_comp_segment(
                        plan,
                        st.threads[u].pc,
                        st.threads[0].pc,
                    ))
                &&& (pc == plan.wait_full_pc + 1 ==> spec_current_p(
                    st.threads[t],
                    plan.wait_full_pred,
                ) == Ok(g.th_wf_passed[t]))
                &&& ((pc == plan.wait_full_pc + 1 && g.th_wf_passed[t]) || (plan.wait_full_pc + 1
                    < pc <= comp_hi) ==> {
                    let s_cur = g.ring.cons_k % stgs;
                    let lap_cur = g.ring.cons_k / stgs;
                    tma_has_acquired(
                        st.tma_acquired[t],
                        pf_full_bar(&rc.l, rc.place, rc.lay, s_cur),
                        lap_cur,
                    )
                })
                &&& (forall|si: nat|
                    si < stgs ==> {
                        let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
                        let cur = if st.consumer_cursor[t].dom().contains(mf) {
                            st.consumer_cursor[t][mf]
                        } else {
                            0nat
                        };
                        let extra: nat = if g.th_iter[t] < num_iters && si == g.th_iter[t] % stgs
                            && ((pc == plan.wait_full_pc + 1 && g.th_wf_passed[t]) || (
                        plan.wait_full_pc + 1 < pc <= plan.loop_back_pc)) {
                            1nat
                        } else {
                            0nat
                        };
                        cur == pf_cons_laps_done(g.th_iter[t], stgs, si) + extra
                    })
            })
        &&& (forall|si: nat|
            si < stgs ==> {
                let me = #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, si);
                let cur0 = if st.consumer_cursor[0].dom().contains(me) {
                    st.consumer_cursor[0][me]
                } else {
                    0nat
                };
                cur0 == g.ring.slots[si as int].lap
            })
    }
}

/// (2) Symbolic register-file agreement for every thread `t in 0..n`.
#[verifier::opaque]
pub open spec fn pf_sym_inv(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    st: CtaState,
) -> bool {
    let n = se.rc.lay.num_threads as nat;
    forall|t: int|
        0 <= t < n ==> {
            let th = #[trigger] st.threads[t];
            let ec = pf_eval_ctx(se.rc, g, t);
            let ac = PfAgreeCtx { l: se.rc.l, place: se.rc.place, ctx: se.contexts[t], ec };
            let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
            plan.sym_at@[th.pc as int].agrees(ac, th, iv)
        }
}

} // verus!
