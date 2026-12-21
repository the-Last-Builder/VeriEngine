//! Single-warp (`32`-thread) `MmaSyncBf16M16N8K16` step existence, determinism,
//! and full invariant preservation (`pipe_common_inv && mma_extra_inv`).
use super::cta_common::*;
use super::cta_inv::*;
use super::cta_mma_inv::*;
use super::cta_mma_sync_pre::*;
use super::cta_wf::*;
use super::plan::*;
use super::ring_state::*;
use super::sym_val::*;
use crate::model_proofs::fragments::core as frag_laws;
use crate::tiled::contraction_eval::*;
use crate::tiled::ctx::*;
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
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Local context for isolated symbolic-agreement preservation across `MmaSyncBf16M16N8K16`.
pub ghost struct MmaSymStepCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub place: Placement,
    pub ctx: ThreadContext,
    pub ec_pre: SymEvalCtx,
    pub ec_post: SymEvalCtx,
    pub sym: SymRegFile,
    pub acc_regs: Seq<RegF32>,
    pub d_f4: [RegF32; 4],
    pub acc_base: int,
}

/// Isolated symbolic-agreement preservation across `MmaSyncBf16M16N8K16` for one lane.
proof fn lemma_mma_sync_sym_agrees(
    ms: MmaSymStepCtx,
    pre_th: ThreadState,
    post_th: ThreadState,
    iv_pre: IdealValues,
    iv_post: IdealValues,
)
    requires
        ms.sym.agrees(&ms.s, &ms.l, &ms.inp, ms.place, ms.ctx, ms.ec_pre, pre_th, iv_pre),
        acc_regs_distinct(ms.acc_regs),
        f_slots_exact_acc(ms.sym, ms.acc_regs),
        0 <= ms.acc_base && ms.acc_base + 4 <= ms.acc_regs.len(),
        ms.d_f4@ == seq![
            ms.acc_regs[ms.acc_base],
            ms.acc_regs[ms.acc_base + 1],
            ms.acc_regs[ms.acc_base + 2],
            ms.acc_regs[ms.acc_base + 3],
        ],
        ms.ec_post.stages == ms.ec_pre.stages && ms.ec_post.tile_k == ms.ec_pre.tile_k
            && ms.ec_post.iter == ms.ec_pre.iter && ms.ec_post.k_limit == ms.ec_pre.k_limit,
        ms.ec_pre.acc_words.len() == ms.acc_regs.len() && ms.ec_pre.acc_ideals.len()
            == ms.acc_regs.len() && ms.ec_pre.acc_has_override.len() == ms.acc_regs.len(),
        ms.ec_post.acc_words.len() == ms.acc_regs.len() && ms.ec_post.acc_ideals.len()
            == ms.acc_regs.len() && ms.ec_post.acc_has_override.len() == ms.acc_regs.len(),
        forall|ai: int|
            0 <= ai < ms.acc_regs.len() && !(ms.acc_base <= ai < ms.acc_base + 4)
                ==> ms.ec_post.acc_words[ai] == ms.ec_pre.acc_words[ai] && ms.ec_post.acc_ideals[ai]
                == ms.ec_pre.acc_ideals[ai] && ms.ec_post.acc_has_override[ai]
                == ms.ec_pre.acc_has_override[ai],
        post_th.mem == pre_th.mem && post_th.r == pre_th.r && post_th.rd == pre_th.rd && post_th.p
            == pre_th.p && post_th.h == pre_th.h && post_th.f.len() == pre_th.f.len(),
        iv_post.words == iv_pre.words,
        forall|r: int|
            0 <= r < post_th.f.len() && r != ms.d_f4[0].id && r != ms.d_f4[1].id && r
                != ms.d_f4[2].id && r != ms.d_f4[3].id ==> post_th.f[r] == pre_th.f[r],
        forall|ru: u32|
            ru != ms.d_f4[0].id && ru != ms.d_f4[1].id && ru != ms.d_f4[2].id && ru != ms.d_f4[3].id
                ==> (#[trigger] iv_post.regs.get(ru)) == iv_pre.regs.get(ru),
        forall|j: int|
            #![trigger ms.d_f4[j]]
            0 <= j < 4 ==> {
                let ai = ms.acc_base + j;
                let rid = ms.d_f4[j].id;
                &&& 0 <= ms.ec_post.acc_words[ai] < 4294967296
                &&& Storage::F32.finite(ms.ec_post.acc_words[ai])
                &&& post_th.f[rid as int] == Some(ms.ec_post.acc_words[ai])
                &&& iv_post.regs.get(rid) == Some(ms.ec_post.acc_ideals[ai])
            },
    ensures
        ms.sym.agrees(&ms.s, &ms.l, &ms.inp, ms.place, ms.ctx, ms.ec_post, post_th, iv_post),
{
    let s = &ms.s;
    let l = &ms.l;
    let inp = &ms.inp;
    let place = ms.place;
    let ctx = ms.ctx;
    let ec_post = ms.ec_post;
    let sym = ms.sym;
    let acc_regs = ms.acc_regs;
    let d_f4 = ms.d_f4;
    let acc_base = ms.acc_base;
    reveal(SymRegFile::agrees);
    reveal(acc_regs_distinct);
    assert forall|k: int| 0 <= k < sym.r@.len() implies match eval_sym_u32(
        s,
        l,
        inp,
        place,
        ctx,
        ec_post,
        #[trigger] sym.r@[k],
    ) {
        Some(v) => 0 <= v < 4294967296 && post_th.r[k] == Some(v),
        None => true,
    } by {
        let _ = sym.r@[k];
    }
    assert forall|k: int| 0 <= k < sym.rd@.len() implies match eval_sym_u64(
        l,
        inp,
        place,
        ctx,
        ec_post,
        #[trigger] sym.rd@[k],
    ) {
        Some(v) => 0 <= v < 18446744073709551616 && post_th.rd[k] == Some(v),
        None => true,
    } by {
        let _ = sym.rd@[k];
    }
    assert forall|k: int| 0 <= k < sym.p@.len() implies match eval_sym_pred(
        ctx,
        ec_post,
        #[trigger] sym.p@[k],
    ) {
        Some(b) => post_th.p[k] == Some(b),
        None => true,
    } by {
        let _ = sym.p@[k];
    }
    assert forall|k: int| 0 <= k < sym.f@.len() implies match eval_sym_f32(
        ec_post,
        #[trigger] sym.f@[k],
    ) {
        Some((bits, cut)) => 0 <= bits < 4294967296 && Storage::F32.finite(bits) && post_th.f[k]
            == Some(bits) && ideal_reg(post_th, iv_post, RegF32 { id: k as u32 }) == Some(cut) && (
        sym_f32_needs_override(ec_post, sym.f@[k]) ==> iv_post.regs.get(k as u32) == Some(cut)),
        None => true,
    } by {
        match sym.f@[k] {
            SymF32::Unknown => {},
            SymF32::Acc(ai) => {
                let aii = ai as int;
                assert(0 <= aii < acc_regs.len() && acc_regs[aii].id as int == k);
                if acc_base <= aii < acc_base + 4 {
                    let j = aii - acc_base;
                    assert(d_f4[j].id as int == k);
                } else {
                    assert(k != d_f4[0].id && k != d_f4[1].id && k != d_f4[2].id && k
                        != d_f4[3].id);
                    let _ = sym.f@[k];
                }
            },
            _ => {},
        }
    }
}

/// Isolated accumulator step-count bound for one `(ai)` slot after `steps[si]`.
proof fn lemma_mma_sync_acc_step_bounds(
    steps: Seq<MmaStepSite>,
    m_panels: u32,
    n_panels: u32,
    k_steps: u32,
    si: int,
    t_iter: nat,
    stp_pre: nat,
    stp_post: nat,
    ai: int,
)
    requires
        m_panels == 1 || m_panels == 2,
        n_panels == 1 || n_panels == 2 || n_panels == 4,
        k_steps == 1 || k_steps == 2 || k_steps == 4,
        0 <= si < steps.len(),
        mma_steps_sorted(steps) && mma_steps_ks_ordered(steps),
        forall|k: int| 0 <= k < steps.len() ==> ((#[trigger] steps[k]).ks as nat) < k_steps as nat,
        forall|mp: int, np: int, ks: int|
            0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks < k_steps as int
                ==> #[trigger] has_mma_step(steps, mp as u32, np as u32, ks as u32),
        0 <= ai < 4 * (m_panels as int) * (n_panels as int),
        ({
            let st = steps[si];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let post_pc = st.pc as nat + 1;
            let panel = ai / 4;
            let mp = panel / (n_panels as int);
            let np = panel % (n_panels as int);
            &&& (st.mp as nat) < m_panels as nat && (st.np as nat) < n_panels as nat
            &&& (st.ks as nat) < k_steps as nat
            &&& t_iter * (k_steps as nat) <= stp_pre <= (t_iter + 1) * (k_steps as nat)
            &&& stp_pre == t_iter * (k_steps as nat) + panel_steps_before(
                steps,
                steps.len() as int,
                st.pc as nat,
                mp as u32,
                np as u32,
            )
            &&& stp_post == t_iter * (k_steps as nat) + panel_steps_before(
                steps,
                steps.len() as int,
                post_pc,
                mp as u32,
                np as u32,
            )
            &&& (if acc_base <= ai < acc_base + 4 {
                stp_post == stp_pre + 1
            } else {
                stp_post == stp_pre
            })
        }),
    ensures
        if steps[si].pc as nat + 1 > steps.last().pc as nat {
            stp_post == (t_iter + 1) * (k_steps as nat)
        } else {
            t_iter * (k_steps as nat) <= stp_post <= (t_iter + 1) * (k_steps as nat)
        },
{
    let st = steps[si];
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    let post_pc = st.pc as nat + 1;
    let panel = ai / 4;
    let j = ai % 4;
    let mp = panel / (n_panels as int);
    let np = panel % (n_panels as int);
    assert(0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j < 4 && 4 * (mp * (
    n_panels as int) + np) + j == ai) by {
        lemma_fundamental_div_mod(ai, 4);
        lemma_fundamental_div_mod(panel, n_panels as int);
        lemma_mod_bound(panel, n_panels as int);
        assert(0 <= panel < (m_panels as int) * (n_panels as int)) by (nonlinear_arith)
            requires
                0 <= ai < 4 * (m_panels as int) * (n_panels as int),
                ai == 4 * panel + j && 0 <= j < 4,
        ;
        assert(mp < m_panels as int) by (nonlinear_arith)
            requires
                panel == (n_panels as int) * mp + np && 0 <= np,
                panel < (m_panels as int) * (n_panels as int) && n_panels > 0,
        ;
    }
    if post_pc > steps.last().pc as nat {
        assert forall|ks: int| 0 <= ks < k_steps as int implies #[trigger] has_panel_step_before(
            steps,
            steps.len() as int,
            post_pc,
            mp as u32,
            np as u32,
            ks,
        ) by {
            assert(has_mma_step(steps, mp as u32, np as u32, ks as u32));
            reveal(has_mma_step);
            reveal(mma_steps_sorted);
            let k = choose|k: int|
                0 <= k < steps.len() && (#[trigger] steps[k]).mp == mp as u32 && steps[k].np
                    == np as u32 && steps[k].ks == ks as u32;
            assert(steps[k].pc <= steps[steps.len() - 1].pc);
        }
        lemma_panel_steps_count_exact(
            steps,
            k_steps,
            mp as u32,
            np as u32,
            k_steps as nat,
            post_pc,
            steps.len() as int,
        );
        assert(t_iter * (k_steps as nat) + (k_steps as nat) == (t_iter + 1) * (k_steps as nat))
            by (nonlinear_arith);
    } else if acc_base <= ai < acc_base + 4 {
        assert(mp == st.mp as int && np == st.np as int) by {
            lemma_fundamental_div_mod_converse(
                ai,
                4,
                (st.mp as int) * (n_panels as int) + (st.np as int),
                ai - acc_base,
            );
            lemma_fundamental_div_mod_converse(
                (st.mp as int) * (n_panels as int) + (st.np as int),
                n_panels as int,
                st.mp as int,
                st.np as int,
            );
        }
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
        assert(stp_post <= (t_iter + 1) * (k_steps as nat)) by (nonlinear_arith)
            requires
                stp_post == t_iter * (k_steps as nat) + (st.ks as nat) + 1,
                (st.ks as nat) + 1 <= k_steps as nat,
        ;
    }
}

/// Helper: prove `pipe_ghost_ok` after `MmaSyncBf16M16N8K16` on `steps[si]`.
proof fn lemma_mma_sync_post_ghost(
    pc: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    si: int,
)
    requires
        pc.valid_env(),
        pc.plan.kind is MmaSync,
        cta_state_shapes(post, 32),
        ({
            let s = &pc.vc.s;
            let l = &pc.vc.l;
            let inp = &pc.vc.inp;
            let place = pc.place();
            let lines = pc.lines();
            let members = pc.members();
            let mem = pc.vc.mem;
            let plan = &pc.plan;
            let num_iters = pc.num_iters();
            let steps = plan.compute->Mma_steps@;
            let n_panels = plan.kind->MmaSync_n_panels;
            let st = steps[si];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let d_f4 = lines[st.pc as int]->Inst_inst->MmaSyncBf16M16N8K16_d_f4;
            &&& 0 <= si < steps.len()
            &&& pipe_ghost_ok(s, l, inp, place, lines, members, mem, plan, num_iters, pre, g)
            &&& mma_acc_steps_ok(plan, pre, g)
            &&& mma_acc_steps_ok(plan, post, g2)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == st.pc as nat)
            &&& g.phase == 1 && 0 < g.k_col <= num_iters
            &&& (forall|lane: int|
                0 <= lane < 32 ==> {
                    let th = #[trigger] post.threads[lane];
                    &&& th.pc == st.pc as nat + 1
                    &&& th.mem == pre.threads[lane].mem
                    &&& th.r == pre.threads[lane].r && th.rd == pre.threads[lane].rd && th.p
                        == pre.threads[lane].p && th.h == pre.threads[lane].h
                    &&& th.f.len() == pre.threads[lane].f.len()
                    &&& (forall|r: int|
                        0 <= r < th.f.len() && r != d_f4[0].id && r != d_f4[1].id && r != d_f4[2].id
                            && r != d_f4[3].id ==> th.f[r] == pre.threads[lane].f[r])
                    &&& (forall|ru: u32|
                        ru != d_f4[0].id && ru != d_f4[1].id && ru != d_f4[2].id && ru != d_f4[3].id
                            ==> (#[trigger] post.ideal_regs[lane].get(ru))
                            == pre.ideal_regs[lane].get(ru))
                    &&& (forall|j: int|
                        #![trigger d_f4[j]]
                        0 <= j < 4 ==> {
                            let ai = acc_base + j;
                            let rid = d_f4[j].id;
                            &&& th.f[rid as int] == Some(g2.acc_words[lane][ai])
                            &&& post.ideal_regs[lane].get(rid) == Some(g2.acc_ideals[lane][ai])
                            &&& acc_elem_ok(plan, inp, members[0], g2, lane, ai)
                        })
                })
            &&& g2.phase == g.phase && g2.k_col == g.k_col && g2.col_end_vc == g.col_end_vc
                && g2.t_iter == g.t_iter && g2.t_arrived == g.t_arrived && g2.store_done
                == g.store_done && g2.store_ev_idx == g.store_ev_idx
            &&& g2.acc_words.len() == 32 && g2.acc_ideals.len() == 32 && g2.acc_steps.len() == 32
            &&& (forall|lane: int|
                0 <= lane < 32 ==> g2.acc_words[lane].len() == plan.kind.num_acc()
                    && g2.acc_ideals[lane].len() == plan.kind.num_acc() && g2.acc_steps[lane].len()
                    == plan.kind.num_acc() && (forall|ai: int|
                    0 <= ai < plan.kind.num_acc() ==> if acc_base <= ai < acc_base + 4 {
                        g2.acc_steps[lane][ai] == g.acc_steps[lane][ai] + 1
                    } else {
                        g2.acc_words[lane][ai] == g.acc_words[lane][ai] && g2.acc_ideals[lane][ai]
                            == g.acc_ideals[lane][ai] && g2.acc_steps[lane][ai]
                            == g.acc_steps[lane][ai]
                    }))
            &&& post.pending_stores == pre.pending_stores && post.global_ideal == pre.global_ideal
        }),
    ensures
        pipe_ghost_ok(
            &pc.vc.s,
            &pc.vc.l,
            &pc.vc.inp,
            pc.place(),
            pc.lines(),
            pc.members(),
            pc.vc.mem,
            &pc.plan,
            pc.num_iters(),
            post,
            g2,
        ),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let mem = pc.vc.mem;
    let plan = &pc.plan;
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
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    let num_acc = plan.kind.num_acc();
    let d_f4 = lines[st.pc as int]->Inst_inst->MmaSyncBf16M16N8K16_d_f4;
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(plan.compute is Mma && plan.wait_full_pc + 1 < loads[0].pc && loads[0].pc < st.pc
        && st.pc < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_exit_pc
        && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == num_acc && plan.acc_regs@.len() == num_acc
        && acc_regs_distinct(plan.acc_regs@) && f_slots_exact_acc(
        plan.sym_at@[st.pc as int],
        plan.acc_regs@,
    ) && sym_subsumes(plan.sym_at@[st.pc as int], plan.sym_at@[(st.pc + 1) as int]) && (
    st.mp as nat) < m_panels as nat && (st.np as nat) < n_panels as nat && (st.ks as nat)
        < k_steps as nat && mma_steps_sorted(steps) && mma_steps_ks_ordered(steps) && (forall|
        k: int,
    |
        0 <= k < steps.len() ==> ((#[trigger] steps[k]).ks as nat) < k_steps as nat) && (forall|
        mp: int,
        np: int,
        ks: int,
    |
        0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= ks < k_steps as int
            ==> #[trigger] has_mma_step(steps, mp as u32, np as u32, ks as u32)) && d_f4@ == seq![
        plan.acc_regs@[acc_base],
        plan.acc_regs@[acc_base + 1],
        plan.acc_regs@[acc_base + 2],
        plan.acc_regs@[acc_base + 3],
    ]) by {
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let _ = steps[si];
        if st.a_load_idx > 0 {
            assert(loads[0].pc < loads[st.a_load_idx as int].pc);
        }
        assert(loads[0].pc <= loads[st.a_load_idx as int].pc < st.pc);
    }
    assert(0 <= acc_base && acc_base + 4 <= plan.acc_regs@.len()) by (nonlinear_arith)
        requires
            0 <= st.mp < m_panels && 0 <= st.np < n_panels,
            acc_base == 4 * ((st.mp as int) * (n_panels as int) + (st.np as int)),
            plan.acc_regs@.len() == 4 * (m_panels as int) * (n_panels as int),
    ;
    reveal(pipe_ghost_ok);
    assert forall|lane: int| 0 <= lane < 32 implies pipe_ghost_thread_ok(
        s,
        l,
        inp,
        place,
        lines,
        members,
        mem,
        plan,
        num_iters,
        post,
        #[trigger] post.threads[lane],
        g2,
        lane,
    ) by {
        let _ = pre.threads[lane];
        assert forall|ai: int| 0 <= ai < num_acc implies #[trigger] acc_elem_ok(
            plan,
            inp,
            members[0],
            g2,
            lane,
            ai,
        ) by {
            if !(acc_base <= ai < acc_base + 4) {
                let _ = g2.acc_words[lane];
                assert(g2.acc_words[lane][ai] == g.acc_words[lane][ai] && g2.acc_ideals[lane][ai]
                    == g.acc_ideals[lane][ai] && g2.acc_steps[lane][ai] == g.acc_steps[lane][ai]);
                reveal(acc_elem_ok);
                assert(acc_elem_ok(plan, inp, members[0], g, lane, ai));
            } else {
                let j = ai - acc_base;
                let _ = post.threads[lane];
                let _ = d_f4[j];
                assert(0 <= j < 4 && acc_base + j == ai);
            }
        }
        let ec_pre = thread_eval_ctx(l, inp, plan, g, lane);
        let ec_post = thread_eval_ctx(l, inp, plan, g2, lane);
        let iv_pre = IdealValues { regs: pre.ideal_regs[lane], words: pre.global_ideal };
        let iv_post = IdealValues { regs: post.ideal_regs[lane], words: post.global_ideal };
        let sym = plan.sym_at@[st.pc as int];
        assert forall|j: int| #![trigger d_f4[j]] 0 <= j < 4 implies {
            let ai = acc_base + j;
            let rid = d_f4[j].id;
            &&& 0 <= ec_post.acc_words[ai] < 4294967296
            &&& Storage::F32.finite(ec_post.acc_words[ai])
            &&& post.threads[lane].f[rid as int] == Some(ec_post.acc_words[ai])
            &&& iv_post.regs.get(rid) == Some(ec_post.acc_ideals[ai])
        } by {
            reveal(acc_elem_ok);
            let ai = acc_base + j;
            assert(acc_elem_ok(plan, inp, members[0], g2, lane, ai));
        }
        let ms = MmaSymStepCtx {
            s: *s,
            l: *l,
            inp: *inp,
            place,
            ctx: members[lane],
            ec_pre,
            ec_post,
            sym,
            acc_regs: plan.acc_regs@,
            d_f4,
            acc_base,
        };
        lemma_mma_sync_sym_agrees(ms, pre.threads[lane], post.threads[lane], iv_pre, iv_post);
        lemma_sym_subsumes_agrees(
            sym,
            plan.sym_at@[(st.pc + 1) as int],
            s,
            l,
            inp,
            place,
            members[lane],
            ec_post,
            post.threads[lane],
            iv_post,
        );
        assert forall|ai: int| 0 <= ai < num_acc implies {
            let stp = #[trigger] g2.acc_steps[lane][ai];
            if post.threads[lane].pc > compute_last_pc(plan) {
                stp == (g2.t_iter[lane] + 1) * (k_steps as nat)
            } else {
                g2.t_iter[lane] * (k_steps as nat) <= stp <= (g2.t_iter[lane] + 1) * (
                k_steps as nat)
            }
        } by {
            let _ = g.acc_steps[lane][ai];
            let panel = ai / 4;
            let j = ai % 4;
            let mp = panel / (n_panels as int);
            let np = panel % (n_panels as int);
            assert(0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j < 4 && 4 * (mp
                * (n_panels as int) + np) + j == ai) by {
                lemma_fundamental_div_mod(ai, 4);
                lemma_fundamental_div_mod(panel, n_panels as int);
                lemma_mod_bound(panel, n_panels as int);
                assert(0 <= panel < (m_panels as int) * (n_panels as int)) by (nonlinear_arith)
                    requires
                        0 <= ai < 4 * (m_panels as int) * (n_panels as int),
                        ai == 4 * panel + j && 0 <= j < 4,
                ;
                assert(mp < m_panels as int) by (nonlinear_arith)
                    requires
                        panel == (n_panels as int) * mp + np && 0 <= np,
                        panel < (m_panels as int) * (n_panels as int) && n_panels > 0,
                ;
            }
            reveal(mma_acc_steps_ok);
            assert(mma_acc_step_slot_ok(plan, pre, g, lane, mp, np, j));
            assert(mma_acc_step_slot_ok(plan, post, g2, lane, mp, np, j));
            lemma_mma_sync_acc_step_bounds(
                steps,
                m_panels,
                n_panels,
                k_steps,
                si,
                g2.t_iter[lane],
                g.acc_steps[lane][ai],
                g2.acc_steps[lane][ai],
                ai,
            );
        }
    }
}

/// Helper: prove `pipe_common_inv` after `MmaSyncBf16M16N8K16` on `steps[si]`.
proof fn lemma_mma_sync_post_common(
    pc: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    si: int,
)
    requires
        pc.valid_env(),
        pc.plan.kind is MmaSync,
        cta_state_shapes(post, 32),
        pc.common_inv(pre, g),
        mma_extra(pc, pre, g),
        ({
            let inp = &pc.vc.inp;
            let lines = pc.lines();
            let members = pc.members();
            let plan = &pc.plan;
            let num_iters = pc.num_iters();
            let steps = plan.compute->Mma_steps@;
            let n_panels = plan.kind->MmaSync_n_panels;
            let st = steps[si];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let d_f4 = lines[st.pc as int]->Inst_inst->MmaSyncBf16M16N8K16_d_f4;
            &&& 0 <= si < steps.len()
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == st.pc as nat)
            &&& g.phase == 1 && 0 < g.k_col <= num_iters
            &&& (forall|lane: int|
                0 <= lane < 32 ==> {
                    let th = #[trigger] post.threads[lane];
                    &&& th.pc == st.pc as nat + 1
                    &&& th.mem == pre.threads[lane].mem
                    &&& th.r == pre.threads[lane].r && th.rd == pre.threads[lane].rd && th.p
                        == pre.threads[lane].p && th.h == pre.threads[lane].h
                    &&& th.f.len() == pre.threads[lane].f.len()
                    &&& (forall|r: int|
                        0 <= r < th.f.len() && r != d_f4[0].id && r != d_f4[1].id && r != d_f4[2].id
                            && r != d_f4[3].id ==> th.f[r] == pre.threads[lane].f[r])
                    &&& (forall|ru: u32|
                        ru != d_f4[0].id && ru != d_f4[1].id && ru != d_f4[2].id && ru != d_f4[3].id
                            ==> (#[trigger] post.ideal_regs[lane].get(ru))
                            == pre.ideal_regs[lane].get(ru))
                    &&& (forall|j: int|
                        #![trigger d_f4[j]]
                        0 <= j < 4 ==> {
                            let ai = acc_base + j;
                            let rid = d_f4[j].id;
                            &&& th.f[rid as int] == Some(g2.acc_words[lane][ai])
                            &&& post.ideal_regs[lane].get(rid) == Some(g2.acc_ideals[lane][ai])
                            &&& acc_elem_ok(plan, inp, members[0], g2, lane, ai)
                        })
                })
            &&& g2.phase == g.phase && g2.k_col == g.k_col && g2.ta == g.ta && g2.rem_arrive
                == g.rem_arrive && g2.col_end_vc == g.col_end_vc && g2.t_iter == g.t_iter
                && g2.t_arrived == g.t_arrived && g2.init_full == g.init_full && g2.init_empty
                == g.init_empty && g2.init_fenced == g.init_fenced && g2.store_done == g.store_done
                && g2.store_ev_idx == g.store_ev_idx
            &&& g2.acc_words.len() == 32 && g2.acc_ideals.len() == 32 && g2.acc_steps.len() == 32
            &&& (forall|lane: int|
                0 <= lane < 32 ==> g2.acc_words[lane].len() == plan.kind.num_acc()
                    && g2.acc_ideals[lane].len() == plan.kind.num_acc() && g2.acc_steps[lane].len()
                    == plan.kind.num_acc() && (forall|ai: int|
                    0 <= ai < plan.kind.num_acc() ==> if acc_base <= ai < acc_base + 4 {
                        g2.acc_steps[lane][ai] == g.acc_steps[lane][ai] + 1
                    } else {
                        g2.acc_words[lane][ai] == g.acc_words[lane][ai] && g2.acc_ideals[lane][ai]
                            == g.acc_ideals[lane][ai] && g2.acc_steps[lane][ai]
                            == g.acc_steps[lane][ai]
                    }))
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
                == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
                && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic && post.barriers == pre.barriers
                && post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
                == pre.barrier_released && post.barrier_release_clock == pre.barrier_release_clock
                && post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma && post.consumer_cursor == pre.consumer_cursor
                && post.pending_loads == pre.pending_loads && post.pending_stores
                == pre.pending_stores && post.bar_epoch == pre.bar_epoch
                && post.block_branch_history == pre.block_branch_history && post.warp_branch_history
                == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
                && post.events == pre.events && post.global_ideal == pre.global_ideal
            &&& (forall|u: int, r: int|
                0 <= u < 32 && 0 <= r < 32 ==> post.vclock[u][r] >= pre.vclock[u][r])
            &&& (forall|u: int, mb: int, ep: nat|
                0 <= u < 32 && tma_has_acquired(pre.tma_acquired[u], mb, ep) ==> tma_has_acquired(
                    post.tma_acquired[u],
                    mb,
                    ep,
                ))
            &&& mma_acc_steps_ok(plan, post, g2)
        }),
    ensures
        pc.common_inv(post, g2),
{
    lemma_pipeline_ctx_elim(pc);
    let s = &pc.vc.s;
    let p = &pc.vc.p;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let base = pc.vc.base;
    let mem = pc.vc.mem;
    let plan = &pc.plan;
    let lines = pc.lines();
    let members = pc.members();
    let place = pc.place();
    let num_iters = pc.num_iters();
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    let st = steps[si];
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    lemma_mma_sync_post_ghost(pc, pre, post, g, g2, si);
    assert(plan.compute is Mma && plan.rl.valid(s, l, &plan.cs) && plan.barsync_pc
        < plan.loop_hdr_pc && plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc
        < plan.prod_br_pc && plan.prod_br_pc + 1 < plan.wait_empty_pc && plan.wait_empty_pc + 1
        < plan.prod_join_pc && plan.prod_join_pc + 1 < plan.wait_full_pc && plan.wait_full_pc + 1
        < loads[0].pc && col_advance_pc(plan) == loads[0].pc && loads[0].pc < st.pc && st.pc
        < plan.arrive_empty_pc && plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_back_pc
        < plan.loop_exit_pc && plan.loop_exit_pc < plan.ret_pc && plan.ret_pc + 1 == lines.len()
        && plan.store_sites@.len() == plan.kind.num_acc()) by {
        reveal(PipelinePlan::geo_valid);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let _ = steps[si];
        if st.a_load_idx > 0 {
            assert(loads[0].pc < loads[st.a_load_idx as int].pc);
        }
        assert(loads[0].pc <= loads[st.a_load_idx as int].pc < st.pc);
    }
    assert(pipe_phase1_ok(s, l, inp, place, lines, members[0], mem, plan, num_iters, post, g2)) by {
        reveal(pipe_phase1_ok);
        assert(forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len()
                == 32) by {
            reveal(ring_bar_vis);
        }
        lemma_ring_bar_vis_preserve(l, place, plan.rl, pre, post);
        lemma_ring_full_bars_frame(l, place, plan.rl, num_iters, g.k_col, g.ta, pre, post);
        lemma_ring_empty_bars_frame(
            l,
            place,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            pre,
            post,
        );
        lemma_ring_active_tiles_mono(
            s,
            l,
            inp,
            place,
            members[0],
            mem,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            pre,
            post,
        );
        lemma_ring_slot_tracking_frame(
            l,
            place,
            plan.rl,
            num_iters,
            g.k_col,
            g.ta,
            g.rem_arrive,
            g.col_end_vc,
            pre,
            post,
        );
        let _ = pre.threads[0];
        assert forall|lane: int| 0 <= lane < 32 implies pipe_phase1_thread_ok(
            l,
            place,
            lines,
            plan,
            num_iters,
            post,
            #[trigger] post.threads[lane],
            g2,
            lane,
        ) by {
            let _ = pre.threads[lane];
            assert(post.threads[lane].pc == st.pc as nat + 1);
            assert(thread_passed_wait_full(lines, plan, pre, lane));
            assert(thread_passed_wait_full(lines, plan, post, lane));
        }
    }
    assert(pre.threads.len() == 32) by {
        reveal(pipe_ghost_ok);
    }
    lemma_pipe_events_frame(s, l, inp, base, members[0], plan, pre, post, g, g2);
}

/// Next ghost state after `MmaSyncBf16M16N8K16` on panel `(st.mp, st.np)` at `steps[si]`.
#[verifier::opaque]
spec fn mma_sync_next_ghost(
    plan: &PipelinePlan,
    arch: TargetArch,
    svc: AsyncService,
    c: int,
    pre: CtaState,
    g: PipeGhost,
    inst: KernelInst,
    st: MmaStepSite,
) -> PipeGhost {
    let n_panels = plan.kind->MmaSync_n_panels;
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    let num_acc = plan.kind.num_acc();
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let w_packed = pre.packed_regs.subrange(0, 32);
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let ord = pre.mma_ordinal[0];
    PipeGhost {
        acc_words: Seq::new(
            32,
            |lane: int|
                Seq::new(
                    num_acc,
                    |ai: int|
                        if acc_base <= ai < acc_base + 4 {
                            let (row, col) = fragments::cd_coord(lane, ai - acc_base);
                            let dot = fragments::mma_dot(inst, r, f, row, col);
                            resolve_bf16_dot(
                                dot,
                                arch,
                                (svc.mma_choices)(c, 0, ord, row, col),
                            )->Some_0 as int
                        } else {
                            g.acc_words[lane][ai]
                        },
                ),
        ),
        acc_ideals: Seq::new(
            32,
            |lane: int|
                Seq::new(
                    num_acc,
                    |ai: int|
                        if acc_base <= ai < acc_base + 4 {
                            let (row, col) = fragments::cd_coord(lane, ai - acc_base);
                            warp_mma::ideal_dot(inst, w_ws, w_packed, row, col)
                        } else {
                            g.acc_ideals[lane][ai]
                        },
                ),
        ),
        acc_steps: Seq::new(
            32,
            |lane: int|
                Seq::new(
                    num_acc,
                    |ai: int|
                        if acc_base <= ai < acc_base + 4 {
                            g.acc_steps[lane][ai] + 1
                        } else {
                            g.acc_steps[lane][ai]
                        },
                ),
        ),
        ..g
    }
}

/// Isolated post-step accumulator-element & ghost-frame preservation (no `mma_extra_inv` in scope).
proof fn lemma_mma_sync_post_acc_elems(
    pc: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    si: int,
) -> (g2: PipeGhost)
    requires
        pc.plan.kind is MmaSync && pc.plan.compute is Mma,
        ({
            let l = &pc.vc.l;
            let inp = &pc.vc.inp;
            let lines = pc.lines();
            let ctx0 = pc.ctx0();
            let svc = pc.vc.svc;
            let plan = &pc.plan;
            let c = pc.c;
            let (m_panels, n_panels, k_steps) = (
                plan.kind->MmaSync_m_panels,
                plan.kind->MmaSync_n_panels,
                plan.kind->MmaSync_k_steps,
            );
            let steps = plan.compute->Mma_steps@;
            let st = steps[si];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let inst = lines[st.pc as int]->Inst_inst;
            let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
            let w_ws = mma_warp0_ws(pre);
            let w_pre = w_ws.threads;
            let w_packed = pre.packed_regs.subrange(0, 32);
            let r = warp::r_bank(w_pre);
            let f = warp::f_bank(w_pre);
            let ord = pre.mma_ordinal[0];
            let k_prev = (g.k_col - 1) as nat;
            let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
            &&& (m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels
                == 4)
            &&& (k_steps == 1 || k_steps == 2 || k_steps == 4)
            &&& 0 <= si < steps.len() && (st.pc as int) < lines.len()
            &&& (st.mp as nat) < m_panels as nat && (st.np as nat) < n_panels as nat
            &&& (st.ks as nat) < k_steps as nat
            &&& g.phase == 1 && g.k_col > 0 && step_idx + 1 <= plan.err.steps_max as nat
            &&& plan.rl.lhs_buf == plan.cs.lhs_buf && plan.rl.rhs_buf == plan.cs.rhs_buf
            &&& (forall|lane: int, ai: int|
                0 <= lane < 32 && acc_base <= ai < acc_base + 4 ==> (
                #[trigger] g.acc_steps[lane][ai]) == step_idx)
            &&& (forall|lane: int, j: int|
                #![trigger post.threads[lane], d_f4[j]]
                0 <= lane < 32 && 0 <= j < 4 ==> {
                    let (row, col) = fragments::cd_coord(lane, j);
                    let dot = fragments::mma_dot(inst, r, f, row, col);
                    let word = resolve_bf16_dot(
                        dot,
                        l.target_arch,
                        (svc.mma_choices)(c, 0, ord, row, col),
                    )->Some_0;
                    let rid = d_f4[j].id;
                    &&& post.threads[lane].f[rid as int] == Some(word as int)
                    &&& post.ideal_regs[lane].get(rid) == Some(
                        warp_mma::ideal_dot(inst, w_ws, w_packed, row, col),
                    )
                })
            &&& (forall|row: int, col: int|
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
                    let g_row = plan.rl.m_axis.eval(ctx0) * (plan.rl.tile_m as int) + r_loc;
                    let g_col = plan.rl.n_axis.eval(ctx0) * (plan.rl.tile_n as int) + c_loc;
                    let batch = cta_batch_prefix(plan.rl, ctx0);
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
                })
        }),
    ensures
        ({
            let l = &pc.vc.l;
            let inp = &pc.vc.inp;
            let lines = pc.lines();
            let ctx0 = pc.ctx0();
            let svc = pc.vc.svc;
            let plan = &pc.plan;
            let c = pc.c;
            let n_panels = plan.kind->MmaSync_n_panels;
            let st = plan.compute->Mma_steps@[si];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            let d_f4 = lines[st.pc as int]->Inst_inst->MmaSyncBf16M16N8K16_d_f4;
            &&& g2 == mma_sync_next_ghost(
                plan,
                l.target_arch,
                svc,
                c,
                pre,
                g,
                lines[st.pc as int]->Inst_inst,
                st,
            )
            &&& g2.phase == g.phase && g2.k_col == g.k_col && g2.ta == g.ta && g2.rem_arrive
                == g.rem_arrive && g2.col_end_vc == g.col_end_vc && g2.t_iter == g.t_iter
                && g2.t_arrived == g.t_arrived && g2.init_full == g.init_full && g2.init_empty
                == g.init_empty && g2.init_fenced == g.init_fenced && g2.store_done == g.store_done
                && g2.store_ev_idx == g.store_ev_idx
            &&& g2.acc_words.len() == 32 && g2.acc_ideals.len() == 32 && g2.acc_steps.len() == 32
            &&& (forall|lane: int|
                0 <= lane < 32 ==> g2.acc_words[lane].len() == plan.kind.num_acc()
                    && g2.acc_ideals[lane].len() == plan.kind.num_acc() && g2.acc_steps[lane].len()
                    == plan.kind.num_acc() && (forall|ai: int|
                    0 <= ai < plan.kind.num_acc() ==> if acc_base <= ai < acc_base + 4 {
                        g2.acc_steps[lane][ai] == g.acc_steps[lane][ai] + 1
                    } else {
                        g2.acc_words[lane][ai] == g.acc_words[lane][ai] && g2.acc_ideals[lane][ai]
                            == g.acc_ideals[lane][ai] && g2.acc_steps[lane][ai]
                            == g.acc_steps[lane][ai]
                    }))
            &&& (forall|lane: int, j: int|
                #![trigger post.threads[lane], d_f4[j]]
                0 <= lane < 32 && 0 <= j < 4 ==> {
                    let ai = acc_base + j;
                    let rid = d_f4[j].id;
                    &&& post.threads[lane].f[rid as int] == Some(g2.acc_words[lane][ai])
                    &&& post.ideal_regs[lane].get(rid) == Some(g2.acc_ideals[lane][ai])
                    &&& acc_elem_ok(plan, inp, ctx0, g2, lane, ai)
                })
        }),
{
    hide(PipelineStepCtx::members);
    hide(fragments::mma_dot);
    hide(resolve_bf16_dot);
    hide(warp_mma::ideal_dot);
    reveal(mma_sync_next_ghost);
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let lines = pc.lines();
    let ctx0 = pc.ctx0();
    let svc = pc.vc.svc;
    let plan = &pc.plan;
    let c = pc.c;
    let (m_panels, n_panels, k_steps) = (
        plan.kind->MmaSync_m_panels,
        plan.kind->MmaSync_n_panels,
        plan.kind->MmaSync_k_steps,
    );
    let st = plan.compute->Mma_steps@[si];
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    let num_acc = plan.kind.num_acc();
    let inst = lines[st.pc as int]->Inst_inst;
    let d_f4 = inst->MmaSyncBf16M16N8K16_d_f4;
    let w_ws = mma_warp0_ws(pre);
    let w_pre = w_ws.threads;
    let w_packed = pre.packed_regs.subrange(0, 32);
    let r = warp::r_bank(w_pre);
    let f = warp::f_bank(w_pre);
    let ord = pre.mma_ordinal[0];
    let k_prev = (g.k_col - 1) as nat;
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    let g2 = mma_sync_next_ghost(plan, l.target_arch, svc, c, pre, g, inst, st);
    assert(0 <= acc_base && acc_base + 4 <= num_acc) by (nonlinear_arith)
        requires
            0 <= st.mp < m_panels && 0 <= st.np < n_panels,
            acc_base == 4 * ((st.mp as int) * (n_panels as int) + (st.np as int)),
            num_acc == 4 * (m_panels as int) * (n_panels as int),
    ;
    assert forall|lane: int, j: int|
        #![trigger post.threads[lane], d_f4[j]]
        0 <= lane < 32 && 0 <= j < 4 implies {
        let ai = acc_base + j;
        let rid = d_f4[j].id;
        &&& post.threads[lane].f[rid as int] == Some(g2.acc_words[lane][ai])
        &&& post.ideal_regs[lane].get(rid) == Some(g2.acc_ideals[lane][ai])
        &&& acc_elem_ok(plan, inp, ctx0, g2, lane, ai)
    } by {
        let ai = acc_base + j;
        assert(0 <= ai < num_acc);
        assert(g.acc_steps[lane][ai] == step_idx && g2.acc_steps[lane][ai] == step_idx + 1);
        frag_laws::lemma_lane_coverage(lane, j, 0);
        let (row, col) = fragments::cd_coord(lane, j);
        assert(0 <= row < 16 && 0 <= col < 8);
        let dot = fragments::mma_dot(inst, r, f, row, col);
        let word = resolve_bf16_dot(
            dot,
            l.target_arch,
            (svc.mma_choices)(c, 0, ord, row, col),
        )->Some_0;
        assert(g2.acc_words[lane][ai] == word as int && g2.acc_ideals[lane][ai]
            == warp_mma::ideal_dot(inst, w_ws, w_packed, row, col));
        assert(acc_local_coord(plan.kind, lane, ai as nat) == (
            16 * (st.mp as int) + row,
            8 * (st.np as int) + col,
        )) by {
            lemma_fundamental_div_mod_converse(
                ai,
                4,
                (st.mp as int) * (n_panels as int) + (st.np as int),
                j,
            );
            lemma_fundamental_div_mod_converse(
                (st.mp as int) * (n_panels as int) + (st.np as int),
                n_panels as int,
                st.mp as int,
                st.np as int,
            );
        }
    }
    g2
}

/// Isolated `mma_acc_steps_ok` and `mma_extra_inv` preservation (zero float/fragment/dot specs in scope).
proof fn lemma_mma_sync_post_extra(
    pc: PipelineStepCtx,
    pre: CtaState,
    post: CtaState,
    g: PipeGhost,
    g2: PipeGhost,
    si: int,
)
    requires
        pc.plan.kind is MmaSync && pc.plan.compute is Mma,
        mma_extra(pc, pre, g),
        ({
            let lines = pc.lines();
            let plan = &pc.plan;
            let (m_panels, n_panels) = (plan.kind->MmaSync_m_panels, plan.kind->MmaSync_n_panels);
            let loads = plan.compute->Mma_loads@;
            let steps = plan.compute->Mma_steps@;
            let st = steps[si];
            let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
            &&& (m_panels == 1 || m_panels == 2) && (n_panels == 1 || n_panels == 2 || n_panels
                == 4)
            &&& 0 <= si < steps.len() && (st.mp as nat) < m_panels as nat && (st.np as nat)
                < n_panels as nat
            &&& mma_steps_sorted(steps) && mma_loads_steps_disjoint(loads, steps)
            &&& loads.len() > 0 && loads[0].pc < st.pc
            &&& (st.pc as int) < lines.len() && st.pc < plan.loop_exit_pc
            &&& lines[st.pc as int] is Inst && lines[st.pc as int]->Inst_inst is MmaSyncBf16M16N8K16
            &&& g.phase == 1 && g.k_col > 0
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] g.t_iter[lane]) == (g.k_col - 1) as nat)
            &&& cta_state_shapes(pre, 32) && cta_state_shapes(post, 32)
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.packed_regs
                == pre.packed_regs && post.pending_wgmmas == pre.pending_wgmmas
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] pre.threads[lane]).pc == st.pc as nat
                    && post.threads[lane].pc == st.pc as nat + 1 && post.threads[lane].r
                    == pre.threads[lane].r)
            &&& g2.phase == g.phase && g2.k_col == g.k_col && g2.t_iter == g.t_iter
            &&& g2.acc_steps.len() == 32
            &&& (forall|lane: int|
                0 <= lane < 32 ==> g2.acc_steps[lane].len() == plan.kind.num_acc() && (forall|
                    ai: int,
                |
                    0 <= ai < plan.kind.num_acc() ==> if acc_base <= ai < acc_base + 4 {
                        g2.acc_steps[lane][ai] == g.acc_steps[lane][ai] + 1
                    } else {
                        g2.acc_steps[lane][ai] == g.acc_steps[lane][ai]
                    }))
        }),
    ensures
        mma_acc_steps_ok(&pc.plan, post, g2),
        mma_extra(pc, post, g2),
{
    hide(PipelineStepCtx::members);
    let s = &pc.vc.s;
    let l = &pc.vc.l;
    let inp = &pc.vc.inp;
    let place = pc.place();
    let lines = pc.lines();
    let ctx0 = pc.ctx0();
    let mem = pc.vc.mem;
    let plan = &pc.plan;
    let (m_panels, n_panels) = (plan.kind->MmaSync_m_panels, plan.kind->MmaSync_n_panels);
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    let st = steps[si];
    let acc_base = 4 * ((st.mp as int) * (n_panels as int) + (st.np as int));
    let num_acc = plan.kind.num_acc();
    assert(mma_acc_steps_ok(plan, post, g2)) by {
        reveal(mma_acc_steps_ok);
        assert forall|lane: int, mp: int, np: int, j: int|
            0 <= lane < 32 && 0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j
                < 4 implies #[trigger] mma_acc_step_slot_ok(plan, post, g2, lane, mp, np, j) by {
            assert(mma_acc_step_slot_ok(plan, pre, g, lane, mp, np, j));
            lemma_panel_steps_step_pc(
                steps,
                steps.len() as int,
                st.pc as nat,
                mp as u32,
                np as u32,
                Some(si),
            );
            let ai = 4 * (mp * (n_panels as int) + np) + j;
            assert(0 <= ai < num_acc) by (nonlinear_arith)
                requires
                    0 <= mp < m_panels as int && 0 <= np < n_panels as int && 0 <= j < 4,
                    ai == 4 * (mp * (n_panels as int) + np) + j,
                    num_acc == 4 * (m_panels as int) * (n_panels as int),
            ;
            let _ = g2.acc_steps[lane];
            if mp == st.mp as int && np == st.np as int {
                assert(acc_base <= ai < acc_base + 4);
            } else {
                assert(!(acc_base <= ai < acc_base + 4)) by {
                    if acc_base <= ai < acc_base + 4 {
                        lemma_fundamental_div_mod_converse(ai, 4, mp * (n_panels as int) + np, j);
                        lemma_fundamental_div_mod_converse(
                            ai,
                            4,
                            (st.mp as int) * (n_panels as int) + (st.np as int),
                            ai - acc_base,
                        );
                        lemma_fundamental_div_mod_converse(
                            mp * (n_panels as int) + np,
                            n_panels as int,
                            mp,
                            np,
                        );
                        lemma_fundamental_div_mod_converse(
                            (st.mp as int) * (n_panels as int) + (st.np as int),
                            n_panels as int,
                            st.mp as int,
                            st.np as int,
                        );
                        assert(false);
                    }
                }
            }
        }
    }
    assert(mma_lockstep_ok(plan, post, g2)) by {
        reveal(mma_lockstep_ok);
        assert forall|u: int| 0 <= u < 32 implies g2.t_iter[u] == g2.t_iter[0] && (
        #[trigger] post.threads[u]).pc == post.threads[0].pc by {
            let _ = g.t_iter[0];
            let _ = g.t_iter[u];
            let _ = pre.threads[0];
            let _ = pre.threads[u];
        }
    }
    assert(prev_tiles_data_ok(s, l, inp, place, ctx0, mem, plan.rl, (g2.k_col - 1) as nat, post))
        by {
        reveal(prev_tiles_data_ok);
        let _ = g.t_iter[0];
    }
    assert(mma_regs_ok(inp, lines, ctx0, plan, post, g2)) by {
        reveal(mma_regs_ok);
        assert forall|lane: int, li2: int, j: int|
            0 <= lane < 32 && 0 <= li2 < loads.len() && 0 <= j
                < 4 implies #[trigger] mma_reg_slot_ok(
            inp,
            lines,
            ctx0,
            plan,
            post,
            g2,
            lane,
            li2,
            j,
        ) by {
            assert(mma_reg_slot_ok(inp, lines, ctx0, plan, pre, g, lane, li2, j));
            let _ = pre.threads[lane];
            let _ = g.t_iter[lane];
            let ld2 = loads[li2];
            if g2.t_iter[lane] == (g2.k_col - 1) as nat && (loads[0].pc as nat)
                < post.threads[lane].pc <= (steps.last().pc as nat) && mma_load_reg_live(
                lines,
                ld2.pc,
                post.threads[lane].pc,
                ld2.dst_r4[j].id,
            ) {
                reveal(mma_loads_steps_disjoint);
                assert(ld2.pc != st.pc);
                assert(ld2.pc < st.pc);
                assert(!line_writes_r(lines[st.pc as int], ld2.dst_r4[j].id));
                assert(mma_load_reg_live(lines, ld2.pc, pre.threads[lane].pc, ld2.dst_r4[j].id));
            }
        }
    }
    assert(mma_extra_inv(s, l, inp, place, lines, ctx0, mem, plan, post, g2));
}

/// Existence, determinism, and full invariant preservation for `MmaSyncBf16M16N8K16` at `steps[si]`.
pub proof fn lemma_mma_step_sync(pc: PipelineStepCtx, pre: CtaState, g: PipeGhost, si: int) -> (res:
    (CtaState, PipeGhost))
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
            let (post, g2) = res;
            let st = pc.plan.compute->Mma_steps@[si];
            &&& cta_state_shapes(post, 32)
            &&& cta_step_warp(
                &pc.vc.l,
                pc.vc.svc,
                pc.c,
                pc.place(),
                pc.lines(),
                pc.members(),
                pre,
                post,
                0,
                st.pc as nat,
            )
            &&& (forall|p2: CtaState|
                cta_state_shapes(p2, 32) && #[trigger] cta_step_warp(
                    &pc.vc.l,
                    pc.vc.svc,
                    pc.c,
                    pc.place(),
                    pc.lines(),
                    pc.members(),
                    pre,
                    p2,
                    0,
                    st.pc as nat,
                ) ==> p2 == post)
            &&& (forall|lane: int|
                0 <= lane < 32 ==> (#[trigger] post.threads[lane]).pc == st.pc as nat + 1)
            &&& pc.common_inv(post, g2)
            &&& mma_extra(pc, post, g2)
            &&& g2.t_iter == g.t_iter
            &&& post.pending_loads == pre.pending_loads
        }),
{
    hide(fragments::mma_dot);
    hide(resolve_bf16_dot);
    hide(warp_mma::ideal_dot);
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
    let k_steps = plan.kind->MmaSync_k_steps;
    let loads = plan.compute->Mma_loads@;
    let steps = plan.compute->Mma_steps@;
    let st = steps[si];
    lemma_plan_rl_kind_valid(plan, s, p, l, lines);
    assert(members.len() == 32 && members[0].target_arch == l.target_arch) by {
        lemma_grid_ctx_env_valid(s, p, l, inp, base, mem, choices, svc, plan, c, 0);
    }
    lemma_mma_sync_pre_state(pc, pre, g, si);
    lemma_mma_sync_pre_cells(pc, pre, g, si);
    assert(plan.compute is Mma && (st.pc as int) < lines.len() && mma_steps_sorted(steps)
        && mma_loads_steps_disjoint(loads, steps) && loads.len() > 0 && loads[0].pc < st.pc && st.pc
        < plan.loop_exit_pc && plan.rl.lhs_buf == plan.cs.lhs_buf && plan.rl.rhs_buf
        == plan.cs.rhs_buf && num_iters * (k_steps as nat) <= plan.err.steps_max as nat) by {
        reveal(PipelinePlan::geo_valid);
        reveal(binding);
        reveal(PipelinePlan::sites_valid);
        reveal(PipelinePlan::compute_valid);
        reveal(mma_compute_sites_ok);
        reveal(mma_loads_sorted);
        let _ = steps[si];
        if st.a_load_idx > 0 {
            assert(loads[0].pc < loads[st.a_load_idx as int].pc);
        }
        assert(loads[0].pc <= loads[st.a_load_idx as int].pc < st.pc);
    }
    let k_prev = (g.k_col - 1) as nat;
    let step_idx = k_prev * (k_steps as nat) + (st.ks as nat);
    assert(step_idx + 1 <= plan.err.steps_max as nat) by (nonlinear_arith)
        requires
            k_prev < num_iters,
            (st.ks as nat) < k_steps as nat,
            num_iters * (k_steps as nat) <= plan.err.steps_max as nat,
            step_idx == k_prev * (k_steps as nat) + (st.ks as nat),
    ;
    let post = lemma_mma_sync_step_warp(l, svc, c, place, lines, members, pre, st.pc as nat);
    let g2 = lemma_mma_sync_post_acc_elems(pc, pre, post, g, si);
    lemma_mma_sync_post_extra(pc, pre, post, g, g2, si);
    lemma_mma_sync_post_common(pc, pre, post, g, g2, si);
    (post, g2)
}

} // verus!
