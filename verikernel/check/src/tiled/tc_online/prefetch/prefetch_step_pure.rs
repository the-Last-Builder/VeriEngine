//! Phase-1 pure single-thread CTA step preservation & existence proofs
//! (`barsync_pc < pc < ret_pc`), including loop-entry symbolic transfer at
//! `loop_hdr_pc - 1` and Blackwell/Hopper compute & epilogue register framing.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_loop::*;
use super::prefetch_sym_step::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// A pure step preserves both views of every unwritten integer register.
pub(super) open spec fn pf_unwritten_regs(se: PfStepEnv, sp: PfStepPair, t: int) -> bool {
    let line = se.lines[sp.pre.threads[t].pc as int];
    &&& (forall|rid: u32|
        (match line {
            FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
            _ => true,
        }) ==> spec_current_r(sp.post.threads[t], Reg32 { id: rid }) == spec_current_r(
            sp.pre.threads[t],
            Reg32 { id: rid },
        ))
    &&& (forall|rid: u32, h: int|
        (match line {
            FlatPtxLine::Inst { inst } => !inst_writes_r(inst, rid),
            _ => true,
        }) ==> sp.post.packed_regs[t].get((rid, h)) == sp.pre.packed_regs[t].get((rid, h)))
}

/// Project only the bounds needed to avoid the collective sites.
pub(super) proof fn lemma_pf_compute_bounds(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
    ensures
        plan.wait_full_pc + 2 <= pf_comp_bounds(plan).0 < plan.arrive_empty_pc,
        plan.wait_full_pc + 2 <= pf_comp_bounds(plan).1 < plan.arrive_empty_pc,
        match plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi { issue_pcs, .. } => issue_pcs@.len() == 4,
            PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => ld_sites@.len() == 16
                && mma_sites@.len() == 32,
        },
{
    reveal(pf_compute_valid);
}

/// Isolated `pf_ctrl_inv` preservation for any Phase-1 pure step on thread `t`.
proof fn lemma_pf_phase1_pure_ctrl(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_ctrl_inv(se, plan, g, sp.pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_pure_pc(plan, sp.pre.threads[t].pc),
        cta_state_shapes(sp.post, se.contexts.len()),
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        sp.post.threads[t].mem == sp.pre.threads[t].mem,
        forall|u: int|
            0 <= u < se.contexts.len() && u != t ==> (#[trigger] sp.post.threads[u])
                == sp.pre.threads[u],
        sp.post.barriers == sp.pre.barriers && sp.post.global_ideal == sp.pre.global_ideal
            && sp.post.barrier_init_owner == sp.pre.barrier_init_owner && sp.post.barrier_released
            == sp.pre.barrier_released && sp.post.barrier_release_clock
            == sp.pre.barrier_release_clock && sp.post.barrier_phase_vclock
            == sp.pre.barrier_phase_vclock && sp.post.barrier_phase_tma == sp.pre.barrier_phase_tma
            && sp.post.pending_loads == sp.pre.pending_loads && sp.post.smem == sp.pre.smem
            && sp.post.smem_ideal == sp.pre.smem_ideal && sp.post.smem_tma_sync
            == sp.pre.smem_tma_sync && sp.post.smem_last_reads == sp.pre.smem_last_reads
            && sp.post.smem_last_write == sp.pre.smem_last_write && sp.post.smem_unpublished_generic
            == sp.pre.smem_unpublished_generic && sp.post.vclock == sp.pre.vclock
            && sp.post.tma_acquired == sp.pre.tma_acquired && sp.post.consumer_cursor
            == sp.pre.consumer_cursor && sp.post.bar_epoch == sp.pre.bar_epoch
            && sp.post.block_branch_history == sp.pre.block_branch_history
            && sp.post.warp_branch_history == sp.pre.warp_branch_history
            && sp.post.wg_branch_history == sp.pre.wg_branch_history,
        cta_threads_well_formed(sp.post),
    ensures
        pf_ctrl_inv(se, plan, g, sp.post),
{
    hide(pf_full_bar);
    hide(pf_cons_laps_done);
    hide(pf_slots_match_pc0);
    hide(pf_is_phase1_pure_pc);
    hide(pf_same_comp_segment);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let pc = sp.pre.threads[t].pc;
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    assert(stgs >= 2 && (n == 128 || n == 32) && pf_num_iters(rc.lay) >= (stgs - 1) as nat) by {
        reveal(PrefetchLayout::valid);
        lemma_div_is_ordered(((stgs - 1) as int) * 64, rc.lay.k_val as int, 64);
    }
    lemma_pf_compute_bounds(se, plan);
    assert(pc != comp_lo && pc != comp_hi && pc != plan.pro_br_pc && pc != plan.loop_br_pc && pc
        != plan.prod.outer_br_pc && pc != plan.prod.inner_br_pc && pc != plan.prod.wait_empty_pc
        && pc != plan.prod.wait_empty_pc + 1 && pc != plan.prod.a_pc && pc != plan.prod.b_pc && pc
        != plan.prod.expect_pc && pc != plan.wait_full_pc && pc != plan.wait_full_pc + 1 && pc
        != plan.arrive_empty_pc && pc != plan.loop_back_pc && pc < plan.ret_pc) by {
        reveal(pf_is_phase1_pure_pc);
    }
    reveal(pf_ctrl_inv);
    lemma_pf_ring_frame(rc, g.ring, sp.pre, sp.post);
    lemma_pf_pure_slots(se, p, plan, g, sp, t);
    assert(pf_slots_match_pc0(plan, g, sp.post));
    let pc2 = sp.post.threads[t].pc;
    assert((comp_lo < pc2 <= comp_hi) == (comp_lo < pc <= comp_hi));
    assert((pc2 <= plan.loop_back_pc) == (pc <= plan.loop_back_pc));
    let w = plan.wait_full_pc + 1;
    let passed = (pc2 == w && g.th_wf_passed[t]) || w < pc2 <= plan.loop_back_pc;
    assert(passed == ((pc == w && g.th_wf_passed[t]) || w < pc <= plan.loop_back_pc));
    if passed && g.th_iter[t] < pf_num_iters(rc.lay) {
        let it = g.th_iter[t];
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, it % stgs);
        assert(sp.post.consumer_cursor[t][mf] == pf_cons_laps_done(it, stgs, it % stgs) + 1);
    }
    lemma_pf_waited_frame(se, plan, PfGhostPair { g, g2: g }, sp, n, t);
    lemma_pf_pure_segments(se, plan, g, sp, t);
    assert(comp_lo < pc2 <= comp_hi ==> pf_same_comp_segment(plan, pc2, sp.post.threads[0].pc));
}

/// One pure instruction stays between the same two collective instructions.
proof fn lemma_pf_pure_segments(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_ctrl_inv(se, plan, g, sp.pre),
        g.phase == 1 && 0 <= t < se.rc.lay.num_threads,
        pf_compute_valid(plan, &se.rc.l, se.lines),
        pf_is_phase1_pure_pc(plan, sp.pre.threads[t].pc),
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads && u != t ==> (#[trigger] sp.post.threads[u])
                == sp.pre.threads[u],
    ensures
        ({
            let (lo, hi) = pf_comp_bounds(plan);
            let n = se.rc.lay.num_threads as nat;
            let pc0 = sp.post.threads[0].pc;
            if lo < pc0 <= hi {
                forall|u: int|
                    #![trigger g.th_iter[u]]
                    #![trigger sp.post.threads[u]]
                    0 <= u < n ==> g.th_iter[u] == g.ring.cons_k && lo < sp.post.threads[u].pc <= hi
                        && pf_same_comp_segment(plan, sp.post.threads[u].pc, pc0)
            } else {
                forall|u: int| 0 <= u < n ==> !(lo < (#[trigger] sp.post.threads[u]).pc <= hi)
            }
        }),
{
    let n = se.rc.lay.num_threads as nat;
    let pc = sp.pre.threads[t].pc;
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    lemma_pf_compute_bounds(se, plan);
    reveal(pf_ctrl_inv);
    assert(pf_same_comp_segment(plan, pc, pc + 1));
    let pc0 = sp.post.threads[0].pc;
    if comp_lo < pc0 <= comp_hi {
        assert forall|u: int|
            #![trigger g.th_iter[u]]
            #![trigger sp.post.threads[u]]
            0 <= u < n implies g.th_iter[u] == g.ring.cons_k && comp_lo < sp.post.threads[u].pc
            <= comp_hi && pf_same_comp_segment(plan, sp.post.threads[u].pc, pc0) by {
            assert(comp_lo < sp.pre.threads[0].pc <= comp_hi);
            assert(comp_lo < sp.pre.threads[u].pc <= comp_hi);
        }
    } else {
        assert forall|u: int| 0 <= u < n implies !(comp_lo < (#[trigger] sp.post.threads[u]).pc
            <= comp_hi) by {
            if comp_lo < sp.pre.threads[u].pc <= comp_hi {
                assert(comp_lo < sp.pre.threads[0].pc <= comp_hi);
            }
        }
    }
}

/// Isolated `pf_acc_inv` preservation for any Phase-1 pure step on thread `t`.
proof fn lemma_pf_phase1_pure_acc(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_ctrl_inv(se, plan, g, sp.pre),
        pf_acc_inv(se, plan, g, sp.pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_pure_pc(plan, sp.pre.threads[t].pc),
        sp.post.threads[t].pc == sp.pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < se.contexts.len() && u != t ==> (#[trigger] sp.post.threads[u])
                == sp.pre.threads[u] && sp.post.ideal_regs[u] == sp.pre.ideal_regs[u]
                && sp.post.packed_regs[u] == sp.pre.packed_regs[u],
        sp.post.global_ideal == sp.pre.global_ideal && sp.post.pending_wgmmas
            == sp.pre.pending_wgmmas && sp.post.wgmma_seen_fence == sp.pre.wgmma_seen_fence
            && sp.post.next_wgmma_group == sp.pre.next_wgmma_group,
        sp.pre.threads[t].pc >= plan.loop_hdr_pc ==> sp.post.threads[t].f == sp.pre.threads[t].f
            && sp.post.ideal_regs[t] == sp.pre.ideal_regs[t] && sp.post.wgmma_unfenced_f
            == sp.pre.wgmma_unfenced_f,
        sp.pre.threads[t].pc == plan.loop_hdr_pc - 1 ==> forall|ai: int|
            0 <= ai < plan.acc_regs().len() ==> spec_current_f(
                sp.post.threads[t],
                #[trigger] plan.acc_regs()[ai],
            ) == Ok(g.acc_words[t][ai]) && ideal_reg(
                sp.post.threads[t],
                IdealValues { regs: sp.post.ideal_regs[t], words: sp.post.global_ideal },
                plan.acc_regs()[ai],
            ) == Some(g.acc_ideals[t][ai]),
        pf_unwritten_regs(se, sp, t),
    ensures
        pf_acc_inv(se, plan, g, sp.post),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    let pc = sp.pre.threads[t].pc;
    let pc0 = sp.pre.threads[0].pc;
    let (comp_lo, comp_hi) = pf_comp_bounds(plan);
    lemma_pf_compute_bounds(se, plan);
    assert(se.contexts.len() >= 32) by {
        reveal(PrefetchLayout::valid);
    }
    assert(pc != comp_lo && pc != comp_hi);
    assert(pf_acc_regs_inv(se, plan, g, sp.post)) by {
        reveal(pf_acc_regs_inv);
        assert(plan.acc_regs().len() == rc.lay.num_acc()) by {
            reveal(PrefetchPlan::geo_valid);
        }
    }
    assert(pf_acc_wgmma_inv(se, plan, g, sp.post)) by {
        reveal(pf_acc_wgmma_inv);
        if let PrefetchFlavor::WgmmaTmaEpi { wgmma_fence_pc, issue_pcs, wgmma_wait_pc, .. } =
            plan.flavor {
            if t == 0 {
                lemma_pf_wgmma_issued_step(issue_pcs@, pc);
            }
            if wgmma_fence_pc < sp.post.threads[0].pc <= wgmma_wait_pc {
                assert(wgmma_fence_pc < pc0 <= wgmma_wait_pc);
                assert(pc >= plan.loop_hdr_pc) by {
                    reveal(pf_ctrl_inv);
                    assert(comp_lo < pc <= comp_hi);
                }
            }
        }
    }
    assert(pf_acc_mma_inv(se, plan, g, sp.post)) by {
        reveal(pf_acc_mma_inv);
        if let PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } = plan.flavor {
            if ld_sites@[0].pc < sp.post.threads[0].pc <= mma_sites@[31].pc {
                assert(ld_sites@[0].pc < pc0 <= mma_sites@[31].pc);
                assert(pf_same_comp_segment(plan, pc, pc0)) by {
                    reveal(pf_ctrl_inv);
                }
                assert forall|ks: int, pi: int|
                    0 <= ks < 4 && 0 <= pi < 4 && ld_sites@[4 * ks + pi].pc < sp.post.threads[0].pc
                        && sp.post.threads[0].pc <= mma_sites@[8 * ks + 7].pc implies {
                    let ld = #[trigger] ld_sites@[4 * ks + pi];
                    forall|lane: int, i: int, h: int|
                        #![trigger pf_ld_frag_cell(rc, g.ring.cons_k, ks, pi, lane, i, h)]
                        #![trigger sp.post.packed_regs[lane].get((ld.dst_r4[i].id, h))]
                        0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2 ==> {
                            let (bits, ideal) = pf_ld_frag_cell(
                                rc,
                                g.ring.cons_k,
                                ks,
                                pi,
                                lane,
                                i,
                                h,
                            );
                            &&& (spec_current_r(sp.post.threads[lane], ld.dst_r4[i]) matches Ok(w)
                                && 0 <= w <= u32::MAX && bf16_half(w as u32, h) as int == bits)
                            &&& sp.post.packed_regs[lane].get((ld.dst_r4[i].id, h)) == Some(ideal)
                        }
                } by {
                    let ld = ld_sites@[4 * ks + pi];
                    assert(ld.pc < pc0 && pc0 <= mma_sites@[8 * ks + 7].pc);
                    assert(ld.pc < pc && pc < mma_sites@[8 * ks + 7].pc);
                    assert forall|i: int| 0 <= i < 4 implies match se.lines[pc as int] {
                        FlatPtxLine::Inst { inst } => !inst_writes_r(
                            inst,
                            (#[trigger] ld.dst_r4[i]).id,
                        ),
                        _ => true,
                    } by {
                        reveal(pf_compute_valid);
                        assert(ld_sites@[4 * ks + pi].dst_r4[i] == ld.dst_r4[i]);
                    }
                }
            }
        }
    }
}

/// Phase-1 pure single-thread CTA step (`barsync_pc < pc < ret_pc`, including `loop_hdr_pc - 1`).
pub proof fn lemma_pf_phase1_pure_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_pure_pc(plan, pre.threads[t].pc),
    ensures
        pf_single_step(se, pre, post, t),
        pf_cta_inv(se, plan, g, post),
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int| 0 <= u < se.contexts.len() && u != t ==> post.threads[u] == pre.threads[u],
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let pc = pre.threads[t].pc;
    let next_sym = lemma_pf_phase1_pure_line_exists(plan, &se.rc.s, p, &se.rc.l, se.lines, pc);
    assert(cta_state_shapes(pre, se.contexts.len()) && cta_threads_well_formed(pre)
        && g.th_iter.len() == se.contexts.len() && g.th_iter[t] <= pf_num_iters(se.rc.lay)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_env_valid_at(se, p, plan, g, t);
    lemma_pf_sym_extract(se, plan, g, pre, t);
    assert(match se.lines[pc as int] {
        FlatPtxLine::Inst { inst } => wgmma_reg_hazard_free(pre.pending_wgmmas, t, inst),
        _ => true,
    }) by {
        if pc < plan.loop_hdr_pc {
            let (comp_lo, comp_hi) = pf_comp_bounds(plan);
            lemma_pf_compute_bounds(se, plan);
            assert(pf_num_iters(se.rc.lay) > 0) by {
                reveal(PrefetchLayout::valid);
            }
            assert(pre.threads[0].pc <= comp_lo) by {
                reveal(pf_ctrl_inv);
                if pre.threads[0].pc > comp_hi {
                    assert(g.ring.cons_k > 0);
                } else if comp_lo < pre.threads[0].pc {
                    assert(comp_lo < pc);
                }
            }
            assert(pre.pending_wgmmas.len() == 0) by {
                reveal(pf_acc_wgmma_inv);
                reveal(pf_acc_mma_inv);
                reveal(PrefetchPlan::geo_valid);
                reveal(PrefetchLayout::valid);
            }
        } else {
            assert(match se.lines[pc as int] {
                FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                _ => true,
            }) by {
                reveal(PrefetchPlan::geo_valid);
            }
            assert(forall|i: int|
                0 <= i < pre.pending_wgmmas.len() ==> (#[trigger] pre.pending_wgmmas[i]).a_reg_ids
                    == Set::<u32>::empty()) by {
                reveal(pf_acc_wgmma_inv);
                reveal(pf_acc_mma_inv);
                reveal(PrefetchPlan::geo_valid);
                reveal(PrefetchLayout::valid);
            }
            lemma_pf_pure_no_mov_f32_hazard(
                &se.rc.l,
                plan.env,
                se.lines[pc as int],
                PfSymPair { st: plan.sym_at@[pc as int], next: next_sym },
                pre.pending_wgmmas,
                t,
            );
        }
    }
    let sc = PfPureStepCtx {
        s: se.rc.s,
        l: se.rc.l,
        inp: se.rc.inp,
        svc: se.svc,
        c: se.c,
        place: se.rc.place,
        lines: se.lines,
        contexts: se.contexts,
        env: plan.env,
        t,
        ec: pf_eval_ctx(se.rc, g, t),
    };
    let post = lemma_pf_pure_cta_step(sc, pre, plan.sym_at@[pc as int], next_sym);
    let sp = PfStepPair { pre, post };
    lemma_pf_step_wf(se, plan, next_sym, sp, t);
    let ac = PfAgreeCtx {
        l: se.rc.l,
        place: se.rc.place,
        ctx: se.contexts[t],
        ec: pf_eval_ctx(se.rc, g, t),
    };
    let iv_post = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
    if pc == plan.loop_hdr_pc - 1 {
        let (regs, hdr) = (plan.acc_regs(), plan.sym_at@[plan.loop_hdr_pc as int]);
        let (words, ideals) = (g.acc_words[t], g.acc_ideals[t]);
        assert(2 <= se.rc.lay.stages <= 16 && hdr.f@.len() <= u32::MAX && regs.len()
            == se.rc.lay.num_acc()) by {
            reveal(PrefetchLayout::valid);
            reveal(PrefetchPlan::geo_valid);
        }
        assert(g.th_iter[t] == 0 && g.ring.cons_k == 0 && pre.threads[0].pc <= pf_comp_bounds(
            plan,
        ).0) by {
            lemma_pf_compute_bounds(se, plan);
            reveal(pf_ctrl_inv);
            reveal(PrefetchLayout::valid);
        }
        assert(words.len() == regs.len() && ideals.len() == regs.len() && g.acc_steps.len()
            == regs.len()) by {
            reveal(pf_acc_regs_inv);
        }
        assert forall|ai: int| 0 <= ai < regs.len() implies (#[trigger] g.acc_steps[ai]) == 0
            && words[ai] == 0int && ideals[ai] == Cut::point(0real) by {
            reveal(pf_acc_wgmma_inv);
            reveal(pf_acc_mma_inv);
            reveal(pf_acc_regs_inv);
            reveal(PrefetchPlan::geo_valid);
            reveal(PrefetchLayout::valid);
            assert(g.acc_steps[ai] == 0);
            assert(pf_acc_val_ok(se.rc, plan, 0, t, ai, words[ai], ideals[ai]));
            reveal(pf_acc_val_ok);
        }
        assert forall|ai: int| 0 <= ai < regs.len() implies ac.ec.acc_words[ai] == 0int
            && ac.ec.acc_ideals[ai] == Cut::point(0real) && !ac.ec.acc_has_override[ai] by {
            assert(g.acc_steps[ai] == 0);
        }
        lemma_pf_loop_entry_agrees(next_sym, hdr, ac, post.threads[t], iv_post, regs);
        assert forall|ai: int| 0 <= ai < regs.len() implies spec_current_f(
            post.threads[t],
            #[trigger] regs[ai],
        ) == Ok(words[ai]) && ideal_reg(post.threads[t], iv_post, regs[ai]) == Some(ideals[ai]) by {
            assert(g.acc_steps[ai] == 0);
        }
    } else if pc >= plan.loop_hdr_pc {
        assert(match se.lines[pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
            _ => true,
        }) by {
            reveal(PrefetchPlan::geo_valid);
        }
    }
    let gp = PfGhostPair { g, g2: g };
    lemma_pf_phase1_pure_ctrl(se, p, plan, g, sp, t);
    lemma_pf_sym_frame_single(se, plan, gp, sp, t);
    lemma_pf_phase1_pure_acc(se, p, plan, g, sp, t);
    lemma_pf_phase1_pure_epi(se, p, plan, g, sp, t);
    assert(pre.pending_loads.len() > 0 ==> (forall|blk: int|
        0 <= blk < se.rc.lay.n_blks ==> !g.epi_store_retired[blk]) && (forall|u: int|
        0 <= u < se.rc.lay.num_threads ==> g.scalar_stored[u] == 0)) by {
        reveal(pf_events_inv);
    }
    lemma_pf_events_frame(se, plan, gp, sp);
    post
}

} // verus!
