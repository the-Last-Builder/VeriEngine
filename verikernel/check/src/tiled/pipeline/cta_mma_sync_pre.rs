//! Pre-step operand readiness and all-cell numerical/ideal soundness for single-warp
//! `MmaSyncBf16M16N8K16` steps in `MmaSync` multi-stage contraction pipelines.
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_inv::*;
use super::cta_mma_sync_cell::*;
use super::cta_wf::*;
use super::plan::*;
use super::ring_layout::*;
use super::sym_val::*;
use crate::model_proofs::fragments::core as frag_laws;
use crate::tiled::contraction_eval::*;
use crate::tiled::ctx::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::fragments;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verikernel_model::warp;
use verikernel_model::warp::product as warp_mma;
use verikernel_model::warp::rounds;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Named pre-step accumulator slot readiness for lane `lane`, fragment index `ic in 0..4`.
pub open spec fn mma_pre_acc_slot_ok(
    plan: &PipelinePlan,
    inp: &InputState,
    ctx0: ThreadContext,
    pre: CtaState,
    g: PipeGhost,
    st: MmaStepSite,
    d_f4: [RegF32; 4],
    lane: int,
    ic: int,
) -> bool {
    let n_panels = plan.kind->MmaSync_n_panels;
    let k_steps = plan.kind->MmaSync_k_steps;
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    let step_idx = ((g.k_col - 1) as nat) * (k_steps as nat) + (st.ks as nat);
    let ai = acc_base + ic;
    &&& g.acc_steps[lane][ai] == step_idx
    &&& acc_elem_ok(plan, inp, ctx0, g, lane, ai)
    &&& (d_f4[ic].id as int) < pre.threads[lane].f.len()
    &&& pre.threads[lane].f[d_f4[ic].id as int] == Some(g.acc_words[lane][ai])
    &&& ideal_reg(pre.threads[lane], mma_warp0_ws(pre).ideals[lane], d_f4[ic]) == Some(
        g.acc_ideals[lane][ai],
    )
}

/// Part 1 of `MmaSyncBf16M16N8K16` pre-step facts: phase, step index, loaded `%r` fragments,
/// accumulator registers, and warp operand/ideal input readiness.
pub proof fn lemma_mma_sync_pre_state(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost, si: int)
    requires
        pc.valid_env(),
        pc.plan.kind is MmaSync,
        cta_threads_well_formed(pre),
        pc.common_inv(pre, g),
        mma_extra(pc, pre, g),
        match &pc.plan.compute {
            ComputeSites::Mma { steps, .. } => 0 <= si < steps@.len() && (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == steps@[si].pc as nat),
            _ => false,
        },
    ensures
        ({
            let plan = &pc.plan;
            let inp = &pc.vc.inp;
            let lines = pc.lines();
            let members = pc.members();
            let num_iters = pc.num_iters();
            let (m_panels, n_panels, k_steps) = (
                plan.kind->MmaSync_m_panels,
                plan.kind->MmaSync_n_panels,
                plan.kind->MmaSync_k_steps,
            );
            let loads = plan.compute->Mma_loads@;
            let st = plan.compute->Mma_steps@[si];
            let a_ld = loads[st.a_load_idx as int];
            let b_ld = loads[st.b_load_idx as int];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let inst = lines[st.pc as int]->Inst_inst;
            let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
            let w_ws = mma_warp0_ws(pre);
            let w_pre = w_ws.threads;
            let w_iv_pre = w_ws.ideals;
            let w_packed = pre.packed_regs.subrange(0, 32);
            let r = warp::r_bank(w_pre);
            let f = warp::f_bank(w_pre);
            let k_prev = (g.k_col - 1) as nat;
            let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
            let exp_b = if st.b_half == 0 {
                [b_ld.dst_r4[0], b_ld.dst_r4[2]]
            } else {
                [b_ld.dst_r4[1], b_ld.dst_r4[3]]
            };
            &&& g.phase == 1 && 0 < g.k_col <= num_iters
            &&& (st.mp as nat) < m_panels as nat && (st.np as nat) < n_panels as nat
            &&& (st.ks as nat) < k_steps as nat
            &&& (st.a_load_idx as int) < loads.len() && (st.b_load_idx as int) < loads.len()
            &&& a_ld.is_a && a_ld.panel == st.mp && a_ld.ks == st.ks && !b_ld.is_a && b_ld.ks
                == st.ks && (if n_panels == 1 {
                b_ld.panel == 0 && st.b_half == 0
            } else {
                b_ld.panel == st.np / 2 && st.b_half == st.np % 2
            })
            &&& match lines[st.pc as int] {
                FlatPtxLine::Inst {
                    inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4: df, a_r4, b_r2, c_f4 },
                } => df@ == seq![
                    plan.acc_regs@[acc_base],
                    plan.acc_regs@[acc_base + 1],
                    plan.acc_regs@[acc_base + 2],
                    plan.acc_regs@[acc_base + 3],
                ] && c_f4@ == df@ && a_r4@ == a_ld.dst_r4@ && b_r2@ == exp_b@,
                _ => false,
            }
            &&& (forall|lane: int| 0 <= lane < 32 ==> (#[trigger] g.t_iter[lane]) == k_prev)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.warp_branch_history[lane])
                    == pre.warp_branch_history[0])
            &&& (forall|lane: int, j: int|
                0 <= lane < 32 && 0 <= j < 4 ==> #[trigger] mma_loaded_reg_ok(
                    inp,
                    members[0],
                    plan.rl,
                    n_panels,
                    k_prev,
                    a_ld,
                    pre,
                    lane,
                    j,
                ))
            &&& (forall|lane: int, idx: int|
                0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == st.b_half as int
                    ==> #[trigger] mma_loaded_reg_ok(
                    inp,
                    members[0],
                    plan.rl,
                    n_panels,
                    k_prev,
                    b_ld,
                    pre,
                    lane,
                    idx,
                ))
            &&& (forall|lane: int, ic: int|
                0 <= lane < 32 && 0 <= ic < 4 ==> #[trigger] mma_pre_acc_slot_ok(
                    plan,
                    inp,
                    members[0],
                    pre,
                    g,
                    st,
                    d_f4,
                    lane,
                    ic,
                ))
            &&& (forall|lane: int, ai: int|
                0 <= lane < 32 && acc_base <= ai < acc_base + 4 ==> (
                #[trigger] g.acc_steps[lane][ai]) == step_idx)
            &&& cta_state_shapes(pre, 32)
            &&& warp::warp_ready(lines, w_pre)
            &&& fragments::mma_operands(inst, r, f)
            &&& warp_mma::ideal_inputs(inst, w_ws, w_packed)
        }),
{
    hide(contraction_exact_real);
    hide(acc_elem_ok);
    hide(Storage::decode);
    hide(Cut::point);
    hide(old_bits);
    hide(kernel_lines);
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    let members = pc.members();
    let place = pc.place();
    let num_iters = pc.num_iters();
    let (m_panels, n_panels, k_steps) = (
        plan.kind->MmaSync_m_panels,
        plan.kind->MmaSync_n_panels,
        plan.kind->MmaSync_k_steps,
    );
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    let st = steps[si];
    let a_ld = loads[st.a_load_idx as int];
    let b_ld = loads[st.b_load_idx as int];
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let exp_b = if st.b_half == 0 {
        [b_ld.dst_r4[0], b_ld.dst_r4[2]]
    } else {
        [b_ld.dst_r4[1], b_ld.dst_r4[3]]
    };
    assert(plan.barsync_pc < plan.wait_full_pc && plan.wait_full_pc + 1 < loads[0].pc && loads[0].pc
        < st.pc && st.pc <= steps.last().pc && steps.last().pc < plan.arrive_empty_pc
        && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc < plan.loop_exit_pc && (
    st.pc as int) < lines.len() && (st.mp as nat) < m_panels as nat && (st.np as nat)
        < n_panels as nat && (st.ks as nat) < k_steps as nat && (st.a_load_idx as int) < loads.len()
        && (st.b_load_idx as int) < loads.len() && a_ld.is_a && a_ld.panel == st.mp && a_ld.ks
        == st.ks && !b_ld.is_a && b_ld.ks == st.ks && (if n_panels == 1 {
        b_ld.panel == 0 && st.b_half == 0
    } else {
        b_ld.panel == st.np / 2 && st.b_half == st.np % 2
    }) && a_ld.pc < st.pc && b_ld.pc < st.pc && mma_step_regs_live(lines, a_ld, b_ld, st)
        && f_slots_exact_acc(plan.sym_at@[st.pc as int], plan.acc_regs@) && plan.acc_regs@.len()
        == plan.kind.num_acc() && acc_regs_distinct(plan.acc_regs@) && mma_steps_sorted(steps)
        && mma_steps_ks_ordered(steps) && (forall|k: int|
        0 <= k < steps.len() ==> ((#[trigger] steps[k]).ks as nat) < k_steps as nat) && (forall|
        mp: int,
        np: int,
        ks: int,
    |
        0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks < k_steps as int
            ==> #[trigger] has_mma_step(steps, mp as u32, np as u32, ks as u32))
        && match lines[st.pc as int] {
        FlatPtxLine::Inst {
            inst: KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 },
        } => d_f4@ == seq![
            plan.acc_regs@[acc_base],
            plan.acc_regs@[acc_base + 1],
            plan.acc_regs@[acc_base + 2],
            plan.acc_regs@[acc_base + 3],
        ] && c_f4@ == d_f4@ && a_r4@ == a_ld.dst_r4@ && b_r2@ == exp_b@,
        _ => false,
    }) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        reveal(mma_steps_sorted);
        let _ = steps[si];
        assert(loads[0].pc <= a_ld.pc < st.pc);
        assert(st.pc <= steps[steps.len() - 1].pc);
    }
    let inst = lines[st.pc as int]->Inst_inst;
    let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
    assert(g.phase == 1 && 0 < g.k_col <= num_iters) by {
        reveal(pipe_ghost_ok);
        if g.phase == 0 {
            reveal(pipe_phase0_threads_ok);
            let _ = pre.threads[0];
        }
        reveal(pipe_phase1_ok);
        let _ = pre.threads[0];
    }
    let k_prev = (g.k_col - 1) as nat;
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    assert(forall|lane: int| 0 <= lane < 32 ==> (#[trigger] g.t_iter[lane]) == k_prev) by {
        reveal(pipe_phase1_ok);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] g.t_iter[lane]) == k_prev by {
            let _ = pre.threads[lane];
        }
    }
    assert(forall|lane: int|
        0 <= lane < 32 ==> (#[trigger] pre.warp_branch_history[lane]) == pre.warp_branch_history[0])
        by {
        reveal(pipe_phase1_ok);
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] pre.warp_branch_history[lane])
            == pre.warp_branch_history[0] by {
            let _ = pre.threads[lane];
        }
    }
    assert(panel_steps_before(steps, steps.len() as int, st.pc as nat, st.mp, st.np)
        == st.ks as nat) by {
        assert((st.mp as int) as u32 == st.mp && (st.np as int) as u32 == st.np);
        assert forall|ks: int| 0 <= ks < st.ks as int implies #[trigger] has_panel_step_before(
            steps,
            steps.len() as int,
            st.pc as nat,
            st.mp,
            st.np,
            ks,
        ) by {
            assert(has_mma_step(steps, (st.mp as int) as u32, (st.np as int) as u32, ks as u32));
            reveal(has_mma_step);
            reveal(mma_steps_sorted);
            reveal(mma_steps_ks_ordered);
            let k = choose|k: int|
                0 <= k < steps.len() && (#[trigger] steps[k]).mp == st.mp && steps[k].np == st.np
                    && steps[k].ks == ks as u32;
            if k > si {
                assert(steps[si].ks < steps[k].ks);
            }
            assert(k < si && steps[k].pc < steps[si].pc);
        }
        assert forall|k: int|
            0 <= k < steps.len() && (#[trigger] steps[k]).mp == st.mp && steps[k].np == st.np && (
            steps[k].pc as nat) < st.pc as nat implies (steps[k].ks as nat) < st.ks as nat by {
            reveal(mma_steps_sorted);
            reveal(mma_steps_ks_ordered);
            if k >= si {
                assert(steps[k].pc >= steps[si].pc);
            }
        }
        lemma_panel_steps_count_exact(
            steps,
            k_steps,
            st.mp,
            st.np,
            st.ks as nat,
            st.pc as nat,
            steps.len() as int,
        );
    }
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let w_iv_pre = w_ws.ideals;
    let w_packed = pre.packed_regs.subrange(0, 32);
    assert(cta_state_shapes(pre, 32) && warp::warp_ready(lines, w_pre)) by {
        reveal(pipe_ghost_ok);
        assert forall|lane: int| 0 <= lane < 32 implies spec_state_well_formed(w_pre[lane]) by {
            assert(w_pre[lane] == pre.threads[lane]);
        }
    }
    assert((forall|lane: int, j: int|
        0 <= lane < 32 && 0 <= j < 4 ==> #[trigger] mma_loaded_reg_ok(
            inp,
            members[0],
            plan.rl,
            n_panels,
            k_prev,
            a_ld,
            pre,
            lane,
            j,
        )) && (forall|lane: int, idx: int|
        0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == st.b_half as int
            ==> #[trigger] mma_loaded_reg_ok(
            inp,
            members[0],
            plan.rl,
            n_panels,
            k_prev,
            b_ld,
            pre,
            lane,
            idx,
        ))) by {
        reveal(mma_regs_ok);
        reveal(mma_step_regs_live);
        assert forall|lane: int, j: int|
            0 <= lane < 32 && 0 <= j < 4 implies #[trigger] mma_loaded_reg_ok(
            inp,
            members[0],
            plan.rl,
            n_panels,
            k_prev,
            a_ld,
            pre,
            lane,
            j,
        ) by {
            assert(mma_reg_slot_ok(
                inp,
                lines,
                members[0],
                plan,
                pre,
                g,
                lane,
                st.a_load_idx as int,
                j,
            ));
        }
        assert forall|lane: int, idx: int|
            0 <= lane < 32 && 0 <= idx < 4 && idx % 2
                == st.b_half as int implies #[trigger] mma_loaded_reg_ok(
            inp,
            members[0],
            plan.rl,
            n_panels,
            k_prev,
            b_ld,
            pre,
            lane,
            idx,
        ) by {
            assert(mma_reg_slot_ok(
                inp,
                lines,
                members[0],
                plan,
                pre,
                g,
                lane,
                st.b_load_idx as int,
                idx,
            ));
        }
    }
    assert(0 <= acc_base && acc_base + 4 <= plan.acc_regs@.len()) by (nonlinear_arith)
        requires
            0 <= st.mp < m_panels && 0 <= st.np < n_panels,
            acc_base == 4 * ((st.mp as int) * (n_panels as int) + (st.np as int)),
            plan.acc_regs@.len() == 4 * (m_panels as int) * (n_panels as int),
    ;
    assert(forall|lane: int, ic: int|
        0 <= lane < 32 && 0 <= ic < 4 ==> #[trigger] mma_pre_acc_slot_ok(
            plan,
            inp,
            members[0],
            pre,
            g,
            st,
            d_f4,
            lane,
            ic,
        )) by {
        reveal(pipe_ghost_ok);
        reveal(mma_acc_steps_ok);
        assert forall|lane: int, ic: int|
            0 <= lane < 32 && 0 <= ic < 4 implies #[trigger] mma_pre_acc_slot_ok(
            plan,
            inp,
            members[0],
            pre,
            g,
            st,
            d_f4,
            lane,
            ic,
        ) by {
            let _ = pre.threads[lane];
            let ai = acc_base + ic;
            assert(mma_acc_step_slot_ok(plan, pre, g, lane, st.mp as int, st.np as int, ic));
            let ec = thread_eval_ctx(l, inp, plan, g, lane);
            assert(w_iv_pre[lane] == IdealValues {
                regs: pre.ideal_regs[lane],
                words: pre.global_ideal,
            });
            lemma_agrees_shapes(
                &plan.sym_at@[st.pc as int],
                s,
                l,
                inp,
                place,
                members[lane],
                ec,
                pre.threads[lane],
                w_iv_pre[lane],
            );
            lemma_agrees_f(
                &plan.sym_at@[st.pc as int],
                s,
                l,
                inp,
                place,
                members[lane],
                ec,
                pre.threads[lane],
                w_iv_pre[lane],
                d_f4[ic],
                g.acc_words[lane][ai],
                g.acc_ideals[lane][ai],
            );
        }
    }
    assert forall|lane: int, ai: int| 0 <= lane < 32 && acc_base <= ai < acc_base + 4 implies (
    #[trigger] g.acc_steps[lane][ai]) == step_idx by {
        let ic = ai - acc_base;
        assert(mma_pre_acc_slot_ok(plan, inp, members[0], pre, g, st, d_f4, lane, ic));
    }
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let a_r4 = inst->MmaSyncBf16M16N8K16_a_r4;
    let b_r2 = inst->MmaSyncBf16M16N8K16_b_r2;
    let c_f4 = inst->MmaSyncBf16M16N8K16_c_f4;
    assert(d_f4@.no_duplicates()) by {
        reveal(acc_regs_distinct);
        assert forall|i: int, j: int| 0 <= i < 4 && 0 <= j < 4 && i != j implies d_f4@[i]
            != d_f4@[j] by {
            let _ = plan.acc_regs@[acc_base + i];
            let _ = plan.acc_regs@[acc_base + j];
        }
    }
    lemma_mma_sync_pre_operands_ideals(
        plan,
        inp,
        members[0],
        pre,
        g,
        n_panels,
        k_prev,
        a_ld,
        b_ld,
        st,
        inst,
        exp_b,
    );
}

/// Isolated `mma_operands` + `ideal_inputs` pack for `lemma_mma_sync_pre_state`.
proof fn lemma_mma_sync_pre_operands_ideals(
    plan: &PipelinePlan,
    inp: &InputState,
    ctx0: ThreadContext,
    pre: CtaState,
    g: PipeGhost,
    n_panels: u32,
    k_prev: nat,
    a_ld: MmaLoadSite,
    b_ld: MmaLoadSite,
    st: MmaStepSite,
    inst: KernelInst,
    exp_b: [Reg32; 2],
)
    requires
        cta_state_shapes(pre, 32),
        st.b_half <= 1,
        match inst {
            KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } => d_f4@.no_duplicates()
                && c_f4@ == d_f4@ && a_r4@ == a_ld.dst_r4@ && b_r2@ == exp_b@,
            _ => false,
        },
        exp_b == (if st.b_half == 0 {
            [b_ld.dst_r4[0], b_ld.dst_r4[2]]
        } else {
            [b_ld.dst_r4[1], b_ld.dst_r4[3]]
        }),
        forall|lane: int, j: int|
            0 <= lane < 32 && 0 <= j < 4 ==> #[trigger] mma_loaded_reg_ok(
                inp,
                ctx0,
                plan.rl,
                n_panels,
                k_prev,
                a_ld,
                pre,
                lane,
                j,
            ),
        forall|lane: int, idx: int|
            0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == st.b_half as int
                ==> #[trigger] mma_loaded_reg_ok(
                inp,
                ctx0,
                plan.rl,
                n_panels,
                k_prev,
                b_ld,
                pre,
                lane,
                idx,
            ),
        forall|lane: int, ic: int|
            0 <= lane < 32 && 0 <= ic < 4 ==> #[trigger] mma_pre_acc_slot_ok(
                plan,
                inp,
                ctx0,
                pre,
                g,
                st,
                inst->MmaSyncBf16M16N8K16_d_f4,
                lane,
                ic,
            ),
    ensures
        ({
            let w_ws = mma_warp0_ws(pre);
            let w_pre = w_ws.threads;
            let w_packed = pre.packed_regs.subrange(0, 32);
            let r = warp::r_bank(w_pre);
            let f = warp::f_bank(w_pre);
            &&& fragments::mma_operands(inst, r, f)
            &&& warp_mma::ideal_inputs(inst, w_ws, w_packed)
        }),
{
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let w_packed = pre.packed_regs.subrange(0, 32);
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
    let a_r4 = inst->MmaSyncBf16M16N8K16_a_r4;
    let b_r2 = inst->MmaSyncBf16M16N8K16_b_r2;
    let c_f4 = inst->MmaSyncBf16M16N8K16_c_f4;
    assert(fragments::mma_operands(inst, r, f)) by {
        assert forall|lane: int, i: int|
            #![trigger fragments::readable(r, lane, a_r4[i].id)]
            #![trigger fragments::readable(r, lane, b_r2[i].id)]
            #![trigger fragments::readable(f, lane, c_f4[i].id)]
            0 <= lane < 32 && 0 <= i < 4 implies {
            &&& fragments::readable(r, lane, a_r4[i].id)
            &&& i < 2 ==> fragments::readable(r, lane, b_r2[i].id)
            &&& fragments::readable(f, lane, c_f4[i].id)
            &&& d_f4[i].id < f[lane].len()
        } by {
            assert(a_r4@[i] == a_ld.dst_r4@[i] && c_f4@[i] == d_f4@[i]);
            assert(w_pre[lane] == pre.threads[lane]);
            assert(mma_pre_acc_slot_ok(plan, inp, ctx0, pre, g, st, d_f4, lane, i));
            assert(mma_loaded_reg_ok(inp, ctx0, plan.rl, n_panels, k_prev, a_ld, pre, lane, i));
            if i < 2 {
                assert(b_r2@[i] == exp_b@[i]);
                let idx = if st.b_half == 0 {
                    2 * i
                } else {
                    2 * i + 1
                };
                assert(mma_loaded_reg_ok(
                    inp,
                    ctx0,
                    plan.rl,
                    n_panels,
                    k_prev,
                    b_ld,
                    pre,
                    lane,
                    idx,
                ));
            }
        }
    }
    assert(warp_mma::ideal_inputs(inst, w_ws, w_packed)) by {
        assert forall|lane: int, i: int|
            #![trigger warp_mma::packed_pair(w_packed[lane], a_r4[i].id)]
            #![trigger warp_mma::packed_pair(w_packed[lane], b_r2[i].id)]
            #![trigger ideal_reg(w_ws.threads[lane], w_ws.ideals[lane], c_f4[i])]
            0 <= lane < 32 && 0 <= i < 4 implies {
            &&& warp_mma::packed_pair(w_packed[lane], a_r4[i].id)
            &&& i < 2 ==> warp_mma::packed_pair(w_packed[lane], b_r2[i].id)
            &&& ideal_reg(w_ws.threads[lane], w_ws.ideals[lane], c_f4[i]) is Some
        } by {
            assert(a_r4@[i] == a_ld.dst_r4@[i] && c_f4@[i] == d_f4@[i]);
            assert(w_pre[lane] == pre.threads[lane] && w_packed[lane] == pre.packed_regs[lane]);
            assert(mma_pre_acc_slot_ok(plan, inp, ctx0, pre, g, st, d_f4, lane, i));
            assert(mma_loaded_reg_ok(inp, ctx0, plan.rl, n_panels, k_prev, a_ld, pre, lane, i));
            if i < 2 {
                assert(b_r2@[i] == exp_b@[i]);
                let idx = if st.b_half == 0 {
                    2 * i
                } else {
                    2 * i + 1
                };
                assert(mma_loaded_reg_ok(
                    inp,
                    ctx0,
                    plan.rl,
                    n_panels,
                    k_prev,
                    b_ld,
                    pre,
                    lane,
                    idx,
                ));
            }
        }
    }
}

/// Isolated input-bound lemma for all 16 `k` lanes of one `(row, col)` cell.
proof fn lemma_mma_k_slice_bounds_all(
    pc: PipelineStepCtx,
    st: MmaStepSite,
    k_prev: nat,
    k_steps: u32,
    row: int,
    col: int,
)
    requires
        pc.valid_env(),
        pc.plan.kind is MmaSync,
        pc.plan.rl.valid(&pc.vc.s, &pc.vc.l, &pc.plan.cs),
        pc.plan.cs.valid(&pc.vc.s),
        pc.plan.rl.tile_k == 16 * k_steps,
        (pc.num_iters() as int) * (pc.plan.rl.tile_k as int) == pc.plan.cs.k_dim.eval(&pc.vc.inp),
        0 <= k_prev < pc.num_iters() && (st.ks as nat) < k_steps as nat,
        0 <= 16 * (st.mp as int) + row < pc.plan.rl.tile_m as int,
        0 <= 8 * (st.np as int) + col < pc.plan.rl.tile_n as int,
    ensures
        forall|k: int|
            0 <= k < 16 ==> #[trigger] mma_k_slice_bounds_ok(
                &pc.vc.inp,
                pc.plan.rl,
                pc.ctx0(),
                st,
                k_prev,
                k_steps,
                row,
                col,
                pc.plan.cs.bound_lhs,
                pc.plan.cs.bound_rhs,
                k,
            ),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let choices = pc.vc.choices;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let num_iters = pc.num_iters();
    lemma_plan_rl_kind_valid(plan, s, p, l, pc.lines());
    lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    let ctx0 = pc.ctx0();
    reveal(binding);
    let r_loc = 16 * (st.mp as int) + row;
    let c_loc = 8 * (st.np as int) + col;
    let g_row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
    let g_col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
    let batch = cta_batch_prefix(plan.rl, ctx0);
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    let k_base = 16 * step_idx;
    assert forall|k: int| 0 <= k < 16 implies #[trigger] mma_k_slice_bounds_ok(
        inp,
        plan.rl,
        ctx0,
        st,
        k_prev,
        k_steps,
        row,
        col,
        plan.cs.bound_lhs,
        plan.cs.bound_rhs,
        k,
    ) by {
        let bsh = eval_dims(plan.cs.batch_dims@, inp);
        match plan.rl.batch_dim {
            None => assert(bsh =~= Seq::<int>::empty()),
            Some((_, bd)) => assert(bsh =~= seq![bd.eval(inp)]),
        }
        assert(0 <= g_row < plan.cs.m_dim.eval(inp) && 0 <= g_col < plan.cs.n_dim.eval(inp) && 0
            <= ((k_base + k as nat) as int) && ((k_base + k as nat) as int) < plan.cs.k_dim.eval(
            inp,
        )) by (nonlinear_arith)
            requires
                0 <= plan.rl.m_axis.eval(ctx0),
                (plan.rl.m_axis.eval(ctx0) + 1) * (plan.rl.tile_m as int) <= plan.cs.m_dim.eval(
                    inp,
                ),
                0 <= r_loc < plan.rl.tile_m as int,
                g_row == plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc,
                0 <= plan.rl.n_axis.eval(ctx0),
                (plan.rl.n_axis.eval(ctx0) + 1) * (plan.rl.tile_n as int) <= plan.cs.n_dim.eval(
                    inp,
                ),
                0 <= c_loc < plan.rl.tile_n as int,
                g_col == plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc,
                0 <= k_prev < num_iters && 0 <= st.ks < k_steps && 0 <= k < 16,
                plan.rl.tile_k == 16 * k_steps,
                (num_iters as int) * (plan.rl.tile_k as int) == plan.cs.k_dim.eval(inp),
                k_base == 16 * (k_prev * (k_steps as nat) + (st.ks as nat)),
        ;
        let pa = batch.push(g_row).push((k_base + k as nat) as int);
        let pb = batch.push(g_col).push((k_base + k as nat) as int);
        assert(inside(bsh.push(plan.cs.m_dim.eval(inp)).push(plan.cs.k_dim.eval(inp)), pa));
        assert(inside(bsh.push(plan.cs.n_dim.eval(inp)).push(plan.cs.k_dim.eval(inp)), pb));
        let _ = tensor_bits(inp, plan.cs.lhs_buf as int, pa);
        let _ = tensor_bits(inp, plan.cs.rhs_buf as int, pb);
    }
}

/// `warp_mma::ideal_dot` depends only on warp thread states and ideals, not event traces.
proof fn lemma_ideal_dot_traces_irrel(
    inst: KernelInst,
    threads: Seq<ThreadState>,
    ideals: Seq<IdealValues>,
    t1: Seq<Seq<MemoryEvent>>,
    t2: Seq<Seq<MemoryEvent>>,
    packed: Seq<Map<(u32, int), Cut>>,
    row: int,
    col: int,
)
    ensures
        warp_mma::ideal_dot(
            inst,
            rounds::WarpState { threads, ideals, traces: t1 },
            packed,
            row,
            col,
        ) == warp_mma::ideal_dot(
            inst,
            rounds::WarpState { threads, ideals, traces: t2 },
            packed,
            row,
            col,
        ),
{
    reveal(warp_mma::ideal_dot);
}

/// Isolated warp-0 A/B loaded-register packing projection (keeps `[Reg32; 4]` array
/// triggers out of `lemma_mma_sync_pre_cells`).
proof fn lemma_mma_sync_pre_ab_regs(
    inp: &InputState,
    ctx0: ThreadContext,
    rl: RingLayout,
    n_panels: u32,
    k_prev: nat,
    a_ld: MmaLoadSite,
    b_ld: MmaLoadSite,
    b_half: u32,
    pre: CtaState,
    w_pre: Seq<ThreadState>,
    w_packed: Seq<Map<(u32, int), Cut>>,
)
    requires
        pre.threads.len() == 32 && pre.packed_regs.len() == 32,
        w_pre == pre.threads.subrange(0, 32),
        w_packed == pre.packed_regs.subrange(0, 32),
        a_ld.is_a && !b_ld.is_a,
        forall|lane: int, j: int|
            0 <= lane < 32 && 0 <= j < 4 ==> #[trigger] mma_loaded_reg_ok(
                inp,
                ctx0,
                rl,
                n_panels,
                k_prev,
                a_ld,
                pre,
                lane,
                j,
            ),
        forall|lane: int, idx: int|
            0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == b_half as int
                ==> #[trigger] mma_loaded_reg_ok(
                inp,
                ctx0,
                rl,
                n_panels,
                k_prev,
                b_ld,
                pre,
                lane,
                idx,
            ),
    ensures
        forall|lane: int, j: int|
            #![trigger w_pre[lane], a_ld.dst_r4[j]]
            0 <= lane < 32 && 0 <= j < 4 ==> {
                let rid = a_ld.dst_r4[j].id;
                let (l0, k0) = mma_load_elem(n_panels, a_ld, lane, j, 0);
                let (l1, k1) = mma_load_elem(n_panels, a_ld, lane, j, 1);
                let b0 = old_bits(inp, rl.lhs_buf as int, lhs_global_pos(ctx0, rl, k_prev, l0, k0));
                let b1 = old_bits(inp, rl.lhs_buf as int, lhs_global_pos(ctx0, rl, k_prev, l1, k1));
                &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
                &&& (rid as int) < w_pre[lane].r.len()
                &&& w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
                &&& w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
                &&& w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
            },
        forall|lane: int, idx: int|
            #![trigger w_pre[lane], b_ld.dst_r4[idx]]
            0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == b_half as int ==> {
                let rid = b_ld.dst_r4[idx].id;
                let (l0, k0) = mma_load_elem(n_panels, b_ld, lane, idx, 0);
                let (l1, k1) = mma_load_elem(n_panels, b_ld, lane, idx, 1);
                let b0 = old_bits(inp, rl.rhs_buf as int, rhs_global_pos(ctx0, rl, k_prev, l0, k0));
                let b1 = old_bits(inp, rl.rhs_buf as int, rhs_global_pos(ctx0, rl, k_prev, l1, k1));
                &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
                &&& (rid as int) < w_pre[lane].r.len()
                &&& w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
                &&& w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
                &&& w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
            },
{
    assert forall|lane: int, j: int|
        #![trigger w_pre[lane], a_ld.dst_r4[j]]
        #![trigger mma_load_elem(n_panels, a_ld, lane, j, 0)]
        0 <= lane < 32 && 0 <= j < 4 implies {
        let rid = a_ld.dst_r4[j].id;
        let (l0, k0) = mma_load_elem(n_panels, a_ld, lane, j, 0);
        let (l1, k1) = mma_load_elem(n_panels, a_ld, lane, j, 1);
        let b0 = old_bits(inp, rl.lhs_buf as int, lhs_global_pos(ctx0, rl, k_prev, l0, k0));
        let b1 = old_bits(inp, rl.lhs_buf as int, lhs_global_pos(ctx0, rl, k_prev, l1, k1));
        &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
        &&& (rid as int) < w_pre[lane].r.len()
        &&& w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
        &&& w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
        &&& w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
    } by {
        assert(mma_loaded_reg_ok(inp, ctx0, rl, n_panels, k_prev, a_ld, pre, lane, j));
        assert(w_pre[lane] == pre.threads[lane] && w_packed[lane] == pre.packed_regs[lane]);
    }
    assert forall|lane: int, idx: int|
        #![trigger w_pre[lane], b_ld.dst_r4[idx]]
        #![trigger mma_load_elem(n_panels, b_ld, lane, idx, 0)]
        0 <= lane < 32 && 0 <= idx < 4 && idx % 2 == b_half as int implies {
        let rid = b_ld.dst_r4[idx].id;
        let (l0, k0) = mma_load_elem(n_panels, b_ld, lane, idx, 0);
        let (l1, k1) = mma_load_elem(n_panels, b_ld, lane, idx, 1);
        let b0 = old_bits(inp, rl.rhs_buf as int, rhs_global_pos(ctx0, rl, k_prev, l0, k0));
        let b1 = old_bits(inp, rl.rhs_buf as int, rhs_global_pos(ctx0, rl, k_prev, l1, k1));
        &&& 0 <= b0 < 65536 && 0 <= b1 < 65536
        &&& (rid as int) < w_pre[lane].r.len()
        &&& w_pre[lane].r[rid as int] == Some(b0 + 65536 * b1)
        &&& w_packed[lane].get((rid, 0int)) == Some(Cut::point(Storage::Bf16.decode(b0)))
        &&& w_packed[lane].get((rid, 1int)) == Some(Cut::point(Storage::Bf16.decode(b1)))
    } by {
        assert(mma_loaded_reg_ok(inp, ctx0, rl, n_panels, k_prev, b_ld, pre, lane, idx));
        assert(w_pre[lane] == pre.threads[lane] && w_packed[lane] == pre.packed_regs[lane]);
    }
}

/// Part 2 of `MmaSyncBf16M16N8K16` pre-step facts: per-cell numerical and ideal soundness.
pub proof fn lemma_mma_sync_pre_cells(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost, si: int)
    requires
        pc.valid_env(),
        pc.plan.kind is MmaSync,
        cta_threads_well_formed(pre),
        pc.common_inv(pre, g),
        mma_extra(pc, pre, g),
        match &pc.plan.compute {
            ComputeSites::Mma { steps, .. } => 0 <= si < steps@.len() && (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == steps@[si].pc as nat),
            _ => false,
        },
    ensures
        ({
            let l = &pc.vc.l;
            let inp = &pc.vc.inp;
            let svc = pc.vc.svc;
            let plan = &pc.plan;
            let c = pc.c;
            let lines = pc.lines();
            let members = pc.members();
            let k_steps = plan.kind->MmaSync_k_steps;
            let st = plan.compute->Mma_steps@[si];
            let inst = lines[st.pc as int]->Inst_inst;
            let w_ws = mma_warp0_ws(pre);
            let w_pre = w_ws.threads;
            let w_packed = pre.packed_regs.subrange(0, 32);
            let r = warp::r_bank(w_pre);
            let f = warp::f_bank(w_pre);
            let ord = pre.mma_ordinal[0];
            let k_prev = (g.k_col - 1) as nat;
            let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
            forall|row: int, col: int|
                #![trigger fragments::mma_dot(inst, r, f, row, col)]
                0 <= row < 16 && 0 <= col < 8 ==> {
                    let dot = fragments::mma_dot(inst, r, f, row, col);
                    let res = resolve_bf16_dot(
                        dot,
                        l.target_arch,
                        (svc.mma_choices)(c, 0, ord, row, col),
                    );
                    let r_loc = 16 * (st.mp as int) + row;
                    let c_loc = 8 * (st.np as int) + col;
                    let g_row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
                    let g_col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
                    let batch = cta_batch_prefix(plan.rl, members[0]);
                    let next_exact = contraction_exact_real(
                        inp,
                        plan.rl.lhs_buf as int,
                        plan.rl.rhs_buf as int,
                        batch,
                        g_row,
                        g_col,
                        16 * (step_idx + 1),
                    );
                    &&& res is Some
                    &&& Storage::F32.finite(res->Some_0 as int)
                    &&& abs(next_exact) <= ((step_idx + 1) as real) * real_dy(plan.err.block_mag)
                    &&& abs(Storage::F32.decode(res->Some_0 as int) - next_exact) <= ((step_idx
                        + 1) as real) * real_dy(plan.err.eps_step)
                    &&& warp_mma::ideal_dot(inst, w_ws, w_packed, row, col) == Cut::point(
                        next_exact,
                    )
                }
        }),
{
    hide(PipelineStepCtx::members);
    hide(old_bits);
    hide(fragments::mma_dot);
    hide(resolve_bf16_dot);
    hide(warp_mma::ideal_dot);
    hide(contraction_exact_real);
    hide(Storage::decode);
    hide(Cut::point);
    hide(real_dy);
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let lines = pc.lines();
    let members = pc.members();
    let num_iters = pc.num_iters();
    let (_, n_panels, k_steps) = (
        plan.kind->MmaSync_m_panels,
        plan.kind->MmaSync_n_panels,
        plan.kind->MmaSync_k_steps,
    );
    let loads = plan.compute->Mma_loads@;
    let st = plan.compute->Mma_steps@[si];
    let a_ld = loads[st.a_load_idx as int];
    let b_ld = loads[st.b_load_idx as int];
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_mma_sync_pre_state(pc, pre, g, si);
    let ac = plan_tc_acc_ctx(l, plan);
    assert(plan.rl.valid(s, l, &plan.cs) && plan.cs.valid(s) && (num_iters as int) * (
    plan.rl.tile_k as int) == plan.cs.k_dim.eval(inp) && num_iters * (k_steps as nat)
        <= plan.err.steps_max as nat && ac.sound()) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        lemma_fundamental_div_mod(plan.cs.k_dim.eval(inp), plan.rl.tile_k as int);
        assert((num_iters as int) * (plan.rl.tile_k as int) == (plan.rl.tile_k as int) * (
        num_iters as int)) by (nonlinear_arith);
    }
    let inst = lines[st.pc as int]->Inst_inst;
    let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
    let k_prev = (g.k_col - 1) as nat;
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    assert(step_idx < plan.err.steps_max as nat) by (nonlinear_arith)
        requires
            k_prev < num_iters,
            (st.ks as nat) < k_steps as nat,
            num_iters * (k_steps as nat) <= plan.err.steps_max as nat,
            step_idx == k_prev * (k_steps as nat) + (st.ks as nat),
    ;
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let w_iv_pre = w_ws.ideals;
    let w_packed = pre.packed_regs.subrange(0, 32);
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let ord = pre.mma_ordinal[0];
    let arch = l.target_arch;
    lemma_mma_sync_pre_ab_regs(
        inp,
        members[0],
        plan.rl,
        n_panels,
        k_prev,
        a_ld,
        b_ld,
        st.b_half,
        pre,
        w_pre,
        w_packed,
    );
    assert forall|row: int, col: int|
        #![trigger fragments::mma_dot(inst, r, f, row, col)]
        0 <= row < 16 && 0 <= col < 8 implies {
        let dot = fragments::mma_dot(inst, r, f, row, col);
        let res = resolve_bf16_dot(dot, arch, (svc.mma_choices)(c, 0, ord, row, col));
        let r_loc = 16 * (st.mp as int) + row;
        let c_loc = 8 * (st.np as int) + col;
        let g_row = plan.rl.m_axis.eval(members[0]) * (plan.rl.tile_m as int) + r_loc;
        let g_col = plan.rl.n_axis.eval(members[0]) * (plan.rl.tile_n as int) + c_loc;
        let batch = cta_batch_prefix(plan.rl, members[0]);
        let next_exact = contraction_exact_real(
            inp,
            plan.rl.lhs_buf as int,
            plan.rl.rhs_buf as int,
            batch,
            g_row,
            g_col,
            16 * (step_idx + 1),
        );
        &&& res is Some
        &&& Storage::F32.finite(res->Some_0 as int)
        &&& abs(next_exact) <= ((step_idx + 1) as real) * real_dy(plan.err.block_mag)
        &&& abs(Storage::F32.decode(res->Some_0 as int) - next_exact) <= ((step_idx + 1) as real)
            * real_dy(plan.err.eps_step)
        &&& warp_mma::ideal_dot(inst, w_ws, w_packed, row, col) == Cut::point(next_exact)
    } by {
        frag_laws::lemma_fragment_coverage(row, col, 0);
        let (lc, ic) = fragments::cd_slot(row, col);
        let c_f4 = inst->MmaSyncBf16M16N8K16_c_f4;
        assert(c_f4@[ic] == d_f4@[ic] && c_f4[ic] == d_f4[ic] && w_pre[lc] == pre.threads[lc]);
        assert(mma_pre_acc_slot_ok(plan, inp, members[0], pre, g, st, d_f4, lc, ic));
        let ai = acc_base + ic;
        let r_loc = 16 * (st.mp as int) + row;
        let c_loc = 8 * (st.np as int) + col;
        assert(acc_local_coord(plan.kind, lc, ai as nat) == (r_loc, c_loc)) by {
            lemma_fundamental_div_mod_converse(
                ai,
                4,
                (st.mp as int) * (n_panels as int) + (st.np as int),
                ic,
            );
            lemma_fundamental_div_mod_converse(
                (st.mp as int) * (n_panels as int) + (st.np as int),
                n_panels as int,
                st.mp as int,
                st.np as int,
            );
        }
        lemma_mma_k_slice_bounds_all(pc, st, k_prev, k_steps, row, col);
        let mc = MmaSyncCellCtx {
            inp: *inp,
            ctx0: members[0],
            rl: plan.rl,
            n_panels,
            k_steps,
            inst,
            a_ld,
            b_ld,
            st,
            w_pre,
            w_iv_pre,
            w_packed,
            k_prev,
        };
        let _ = lemma_mma_sync_cell_ok(
            mc,
            ac,
            g.acc_words[lc][ai],
            (svc.mma_choices)(c, 0, ord, row, col),
            row,
            col,
        );
        lemma_ideal_dot_traces_irrel(
            inst,
            w_pre,
            w_iv_pre,
            Seq::new(32, |_: int| Seq::empty()),
            w_ws.traces,
            w_packed,
            row,
            col,
        );
    }
}

/// Construct the unique `cta_step_warp` successor `post` for `MmaSyncBf16M16N8K16` at `pc`.
pub proof fn lemma_mma_sync_step_warp(
    l: &CoreLaunch,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    members: Seq<ThreadContext>,
    pre: CtaState,
    pc: nat,
) -> (post: CtaState)
    requires
        members.len() == 32 && cta_state_shapes(pre, 32) && pc < lines.len(),
        members[0].target_arch == l.target_arch,
        pre.pending_wgmmas.len() == 0,
        forall|lane: int|
            0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == pc
                && pre.warp_branch_history[lane] == pre.warp_branch_history[0],
        lines[pc as int] is Inst && lines[pc as int]->Inst_inst is MmaSyncBf16M16N8K16,
        ({
            let inst = lines[pc as int]->Inst_inst;
            let w_ws = mma_warp0_ws(pre);
            let w_pre = w_ws.threads;
            let w_packed = pre.packed_regs.subrange(0, 32);
            let r = warp::r_bank(w_pre);
            let f = warp::f_bank(w_pre);
            let ord = pre.mma_ordinal[0];
            &&& warp::warp_ready(lines, w_pre)
            &&& fragments::mma_operands(inst, r, f)
            &&& warp_mma::ideal_inputs(inst, w_ws, w_packed)
            &&& (forall|row: int, col: int|
                #![trigger fragments::mma_dot(inst, r, f, row, col)]
                0 <= row < 16 && 0 <= col < 8 ==> resolve_bf16_dot(
                    fragments::mma_dot(inst, r, f, row, col),
                    l.target_arch,
                    (svc.mma_choices)(c, 0, ord, row, col),
                ) is Some)
        }),
    ensures
        ({
            let inst = lines[pc as int]->Inst_inst;
            let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
            let w_ws = mma_warp0_ws(pre);
            let w_pre = w_ws.threads;
            let w_packed = pre.packed_regs.subrange(0, 32);
            let r = warp::r_bank(w_pre);
            let f = warp::f_bank(w_pre);
            let ord = pre.mma_ordinal[0];
            &&& cta_state_shapes(post, 32)
            &&& cta_step_warp(l, svc, c, place, lines, members, pre, post, 0, pc)
            &&& (forall|p2: CtaState|
                cta_state_shapes(p2, 32) && #[trigger] cta_step_warp(
                    l,
                    svc,
                    c,
                    place,
                    lines,
                    members,
                    pre,
                    p2,
                    0,
                    pc,
                ) ==> p2 == post)
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
                == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
                && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic && post.barriers == pre.barriers
                && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
                && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor
                && post.pending_loads == pre.pending_loads && post.pending_stores
                == pre.pending_stores && post.pending_wgmmas == pre.pending_wgmmas
                && post.packed_regs == pre.packed_regs && post.bar_epoch == pre.bar_epoch
                && post.block_branch_history == pre.block_branch_history && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
                && post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& (forall|u: int, rr: int|
                0 <= u < 32 && 0 <= rr < 32 ==> post.vclock[u][rr] >= pre.vclock[u][rr])
            &&& (forall|u: int, mb: int, ep: nat|
                0 <= u < 32 && tma_has_acquired(pre.tma_acquired[u], mb, ep) ==> tma_has_acquired(
                    post.tma_acquired[u],
                    mb,
                    ep,
                ))
            &&& (forall|lane: int|
                0 <= lane < 32 ==> {
                    let th = #[trigger] post.threads[lane];
                    &&& th.pc == pc + 1
                    &&& th.mem == pre.threads[lane].mem
                    &&& th.r == pre.threads[lane].r && th.rd == pre.threads[lane].rd && th.p
                        == pre.threads[lane].p && th.h == pre.threads[lane].h
                    &&& th.f.len() == pre.threads[lane].f.len()
                    &&& (forall|rr: int|
                        0 <= rr < th.f.len() && rr != d_f4[0].id && rr != d_f4[1].id && rr
                            != d_f4[2].id && rr != d_f4[3].id ==> th.f[rr]
                            == pre.threads[lane].f[rr])
                    &&& (forall|ru: u32|
                        ru != d_f4[0].id && ru != d_f4[1].id && ru != d_f4[2].id && ru != d_f4[3].id
                            ==> (#[trigger] post.ideal_regs[lane].get(ru))
                            == pre.ideal_regs[lane].get(ru))
                    &&& (forall|j: int|
                        #![trigger d_f4[j]]
                        0 <= j < 4 ==> {
                            let (row, col) = fragments::cd_coord(lane, j);
                            let dot = fragments::mma_dot(inst, r, f, row, col);
                            let word = resolve_bf16_dot(
                                dot,
                                l.target_arch,
                                (svc.mma_choices)(c, 0, ord, row, col),
                            )->Some_0;
                            let rid = d_f4[j].id;
                            &&& th.f[rid as int] == Some(word as int)
                            &&& post.ideal_regs[lane].get(rid) == Some(
                                warp_mma::ideal_dot(inst, w_ws, w_packed, row, col),
                            )
                        })
                })
        }),
{
    hide(fragments::mma_dot);
    hide(resolve_bf16_dot);
    hide(warp_mma::ideal_dot);
    let inst = lines[pc as int]->Inst_inst;
    let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let w_iv_pre = w_ws.ideals;
    let w_packed = pre.packed_regs.subrange(0, 32);
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let ord = pre.mma_ordinal[0];
    let arch = l.target_arch;
    let w_writes = Seq::new(
        32,
        |lane: int|
            Seq::new(
                4,
                |i: int|
                    {
                        let (row, col) = fragments::cd_coord(lane, i);
                        let dot = fragments::mma_dot(inst, r, f, row, col);
                        let word = resolve_bf16_dot(
                            dot,
                            arch,
                            (svc.mma_choices)(c, 0, ord, row, col),
                        )->Some_0;
                        (d_f4[i], word)
                    },
            ),
    );
    let next_threads = warp::commit(w_pre, w_writes);
    let w_iv_post_exp = warp_mma::ideal_commit(inst, w_ws, w_packed);
    let next_ideal_regs = Seq::new(32, |lane: int| w_iv_post_exp[lane].regs);
    let vc_w = vclock_join_range(pre.vclock, 0, 32, 32);
    let clk_w = vc_w[0] + 1;
    let vc_after = vc_w.update(0, clk_w);
    let acq_w = tma_acq_join_range(pre.tma_acquired, 0, 32);
    lemma_vclock_join_ge(pre.vclock, 0, 32, 32, 0, 0);
    let post = CtaState {
        threads: next_threads,
        ideal_regs: next_ideal_regs,
        vclock: Seq::new(32, |_: int| vc_after),
        tma_acquired: Seq::new(32, |_: int| acq_w),
        wgmma_unfenced_f: mark_unfenced_f(pre.wgmma_unfenced_f, 0, inst),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        mma_ordinal: pre.mma_ordinal.update(0, ord + 1),
        ..pre
    };
    assert(cta_step_warp(l, svc, c, place, lines, members, pre, post, 0, pc) && (forall|
        p2: CtaState,
    |
        cta_state_shapes(p2, 32) && #[trigger] cta_step_warp(
            l,
            svc,
            c,
            place,
            lines,
            members,
            pre,
            p2,
            0,
            pc,
        ) ==> p2 == post)) by {
        assert forall|lane: int| 0 <= lane < 32 implies w_iv_post_exp[lane].words
            == post.global_ideal by {
            assert(w_iv_pre[lane].words == pre.global_ideal);
        }
        let w_iv_step = Seq::new(
            32,
            |lane: int|
                IdealValues { regs: pre.ideal_regs[32 * 0 + lane], words: pre.global_ideal },
        );
        assert(w_iv_pre =~= w_iv_step);
        assert(w_ws == rounds::WarpState {
            threads: pre.threads.subrange(32 * 0int, 32 * 0int + 32),
            ideals: w_iv_step,
            traces: pre.events.subrange(32 * 0int, 32 * 0int + 32),
        });
        assert forall|lane: int| 0 <= lane < 32 implies (#[trigger] w_pre[lane]).pc == pc
            && pre.warp_branch_history[32 * 0 + lane] == pre.warp_branch_history[32 * 0int] by {
            assert(w_pre[lane] == pre.threads[lane]);
        }
        assert forall|t: int| 0 <= t < 32 implies #[trigger] wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            inst,
        ) by {
            assert(pre.pending_wgmmas.len() == 0);
        }
        reveal(cta_step_warp);
        let step_writes = Seq::new(
            32,
            |lane: int|
                Seq::new(
                    4,
                    |i: int|
                        {
                            let (row, col) = fragments::cd_coord(lane, i);
                            let dot = fragments::mma_dot(inst, r, f, row, col);
                            let word = resolve_bf16_dot(
                                dot,
                                members[0].target_arch,
                                (svc.mma_choices)(c, 0, ord, row, col),
                            )->Some_0;
                            (d_f4[i], word)
                        },
                ),
        );
        assert(w_writes =~= step_writes) by {
            assert forall|lane: int| 0 <= lane < 32 implies w_writes[lane]
                =~= step_writes[lane] by {
                assert(members[0].target_arch == arch);
            }
        }
        assert(post.threads.subrange(0, 32) =~= next_threads);
        assert(Seq::new(
            32,
            |lane: int|
                IdealValues { regs: post.ideal_regs[32 * 0 + lane], words: post.global_ideal },
        ) =~= w_iv_post_exp);
        assert(post.vclock =~= Seq::new(
            32,
            |t: int|
                if 0 <= t < 32 {
                    vc_after
                } else {
                    pre.vclock[t]
                },
        ));
        assert(post.tma_acquired =~= Seq::new(
            32,
            |t: int|
                if 0 <= t < 32 {
                    acq_w
                } else {
                    pre.tma_acquired[t]
                },
        ));
        assert forall|p2: CtaState|
            cta_state_shapes(p2, 32) && #[trigger] cta_step_warp(
                l,
                svc,
                c,
                place,
                lines,
                members,
                pre,
                p2,
                0,
                pc,
            ) implies p2 == post by {
            assert(p2.threads =~= p2.threads.subrange(0, 32));
            assert(p2.ideal_regs =~= post.ideal_regs) by {
                let iv2 = Seq::new(
                    32,
                    |lane: int|
                        IdealValues { regs: p2.ideal_regs[32 * 0 + lane], words: p2.global_ideal },
                );
                assert(iv2 == w_iv_post_exp);
                assert forall|lane: int| 0 <= lane < 32 implies p2.ideal_regs[lane]
                    == post.ideal_regs[lane] by {
                    assert(iv2[lane].regs == w_iv_post_exp[lane].regs);
                }
            }
        }
    }
    assert forall|u: int, rr: int| 0 <= u < 32 && 0 <= rr < 32 implies post.vclock[u][rr]
        >= pre.vclock[u][rr] by {
        lemma_vclock_join_ge(pre.vclock, 0, 32, 32, u, rr);
    }
    assert forall|u: int, mb: int, ep: nat|
        0 <= u < 32 && tma_has_acquired(pre.tma_acquired[u], mb, ep) implies tma_has_acquired(
        post.tma_acquired[u],
        mb,
        ep,
    ) by {
        lemma_tma_acq_join_ge(pre.tma_acquired, 0, 32, u, mb, ep);
    }
    assert(d_f4[0].id != d_f4[1].id && d_f4[0].id != d_f4[2].id && d_f4[0].id != d_f4[3].id
        && d_f4[1].id != d_f4[2].id && d_f4[1].id != d_f4[3].id && d_f4[2].id != d_f4[3].id) by {
        assert(d_f4@.no_duplicates());
    }
    assert forall|lane: int| 0 <= lane < 32 implies {
        let th = #[trigger] post.threads[lane];
        &&& th.pc == pc + 1
        &&& th.mem == pre.threads[lane].mem
        &&& th.r == pre.threads[lane].r && th.rd == pre.threads[lane].rd && th.p
            == pre.threads[lane].p && th.h == pre.threads[lane].h
        &&& th.f.len() == pre.threads[lane].f.len()
        &&& (forall|rr: int|
            0 <= rr < th.f.len() && rr != d_f4[0].id && rr != d_f4[1].id && rr != d_f4[2].id && rr
                != d_f4[3].id ==> th.f[rr] == pre.threads[lane].f[rr])
        &&& (forall|ru: u32|
            ru != d_f4[0].id && ru != d_f4[1].id && ru != d_f4[2].id && ru != d_f4[3].id ==> (
            #[trigger] post.ideal_regs[lane].get(ru)) == pre.ideal_regs[lane].get(ru))
        &&& (forall|j: int|
            #![trigger d_f4[j]]
            0 <= j < 4 ==> {
                let (row, col) = fragments::cd_coord(lane, j);
                let dot = fragments::mma_dot(inst, r, f, row, col);
                let word = resolve_bf16_dot(
                    dot,
                    arch,
                    (svc.mma_choices)(c, 0, ord, row, col),
                )->Some_0;
                let rid = d_f4[j].id;
                &&& th.f[rid as int] == Some(word as int)
                &&& post.ideal_regs[lane].get(rid) == Some(
                    warp_mma::ideal_dot(inst, w_ws, w_packed, row, col),
                )
            })
    } by {
        assert(w_pre[lane] == pre.threads[lane]);
        assert(w_iv_pre[lane].regs == pre.ideal_regs[lane] && 32 * 0 + lane == lane);
        assert forall|j: int| #![trigger d_f4[j]] 0 <= j < 4 implies {
            let (row, col) = fragments::cd_coord(lane, j);
            let dot = fragments::mma_dot(inst, r, f, row, col);
            let word = resolve_bf16_dot(dot, arch, (svc.mma_choices)(c, 0, ord, row, col))->Some_0;
            let rid = d_f4[j].id;
            &&& post.threads[lane].f[rid as int] == Some(word as int)
            &&& post.ideal_regs[lane].get(rid) == Some(
                warp_mma::ideal_dot(inst, w_ws, w_packed, row, col),
            )
        } by {
            let _ = fragments::readable(f, lane, inst->MmaSyncBf16M16N8K16_c_f4[j].id);
            assert((d_f4[j].id as int) < f[lane].len());
            if j == 0 {
            } else if j == 1 {
            } else if j == 2 {
            } else {
                assert(j == 3);
            }
        }
    }
    post
}

} // verus!
