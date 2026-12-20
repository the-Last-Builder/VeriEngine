//! Single-thread arithmetic and control flow, including loop entry and the backedge.
use super::super::plan_geo::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::super::sym_step::*;
use super::super::WgEpiloguePlan;
use super::pcs_facts::*;
use super::step::*;
use super::*;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::kernel_lines;
use verimath_model::opspec::OpSpec;

verus! {

/// Extract `wg_step_sym_inst` and `wg_sym_file_wf` for a single pure PC in prologue/producer.
pub proof fn lemma_wg_prod_pure_line_at(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
    pc: int,
) -> (out: WgSymFile)
    requires
        wg_plan_valid(s, p, l, plan),
        (0 <= pc < plan.pcs.init_bra_pc as int) || ((plan.pcs.init_bra_pc as int) < pc < (
        plan.pcs.init_fence_pc as int) && !wg_is_ring_init_pc(plan, pc) && match plan.epilogue {
            WgEpiloguePlan::TmaStoreS2g { epi_bar_init_pc, .. } => pc != epi_bar_init_pc as int,
            WgEpiloguePlan::GlobalStore { .. } => true,
        }) || ((plan.pcs.bar_sync_pc as int) < pc < (plan.pcs.split_bra_pc as int)) || ((
        plan.pcs.prod_dec_pc as int) < pc < (plan.pcs.prod_leader_bra_pc as int)) || ((
        plan.pcs.prod_leader_bra_pc as int) < pc < (plan.pcs.prod_hdr_pc as int)) || ((
        plan.pcs.prod_hdr_pc as int) < pc < (plan.pcs.prod_cond_bra_pc as int)) || ((
        plan.pcs.prod_cond_bra_pc as int) < pc < (plan.pcs.prod_wait_label_pc as int)) || ((
        plan.pcs.prod_wait_bra_pc as int) < pc < (plan.pcs.prod_tma_a_pc as int)) || ((
        plan.pcs.prod_tx_pc as int) < pc < (plan.pcs.prod_back_bra_pc as int)),
    ensures
        ({
            let lines = kernel_lines(p);
            let sym = plan.sym_at@;
            &&& 0 <= pc < lines.len()
            &&& pc + 1 < sym.len()
            &&& wg_sym_file_wf(plan.layout, wg_plan_epi_off(plan), sym[pc])
            &&& lines[pc] is Inst
            &&& wg_step_sym_inst(
                plan.layout,
                wg_plan_epi_off(plan),
                wg_plan_c_param_id(plan),
                sym[pc],
                lines[pc]->Inst_inst,
                out,
            )
            &&& if pc + 1 == plan.pcs.prod_hdr_pc as int {
                wg_loop_entry_ok(out, sym[pc + 1], true)
            } else {
                out == sym[pc + 1]
            }
            &&& !(lines[pc]->Inst_inst is SubU32)
            &&& !(lines[pc]->Inst_inst is MovF32)
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    let lines = kernel_lines(p);
    if pc + 1 == plan.pcs.prod_hdr_pc as int {
        choose|out: WgSymFile| #[trigger]
            wg_step_sym_inst(
                plan.layout,
                wg_plan_epi_off(plan),
                wg_plan_c_param_id(plan),
                plan.sym_at@[pc],
                lines[pc]->Inst_inst,
                out,
            ) && wg_loop_entry_ok(out, plan.sym_at@[pc + 1], true)
    } else {
        plan.sym_at@[pc + 1]
    }
}

impl Step {
    pub open spec fn next_pc(self) -> nat {
        let p = self.plan.pcs;
        let pc = self.pc();
        if pc == p.init_bra_pc && self.t != 0 {
            p.init_join_pc as nat
        } else if pc == p.prod_leader_bra_pc && self.t != 0 {
            p.prod_skip_label_pc as nat
        } else if pc == p.prod_cond_bra_pc && self.iter() == self.plan.layout.trips() {
            p.prod_exit_label_pc as nat
        } else if pc == p.prod_wait_bra_pc && self.pre.threads[0].p[wg_wait_pred(
            self.ctx.lines(),
            p.prod_wait_pc,
        ).id as int] == Some(false) {
            p.prod_wait_label_pc as nat
        } else if pc == p.prod_back_bra_pc {
            p.prod_hdr_pc as nat
        } else if pc == p.prod_done_bra_pc {
            p.done_label_pc as nat
        } else {
            (pc + 1) as nat
        }
    }

    pub open spec fn next_iter(self) -> nat {
        if self.pc() == self.plan.pcs.prod_back_bra_pc {
            self.iter() + 1
        } else {
            self.iter()
        }
    }

    pub open spec fn next_hist(self, scope: CollectiveScope, hist: Seq<Seq<(nat, bool)>>) -> Seq<
        Seq<(nat, bool)>,
    > {
        if self.pc() == self.plan.pcs.split_bra_pc {
            record_branch_history(self.ctx.lines(), hist, self.t, self.pc() as nat, false, scope)
        } else {
            hist
        }
    }

    pub open spec fn next_matches(self, post: CtaState) -> bool {
        let pc = self.next_pc();
        let p = self.plan.pcs;
        (pc < p.prod_exit_label_pc && (self.t == 0 || pc <= p.prod_leader_bra_pc))
            ==> self.plan.sym_at@[pc as int].matches_thread(
            wg_eval_env(self.ctx, self.plan, self.t, self.next_iter()),
            post.threads[self.t],
        )
    }

    pub open spec fn ordinary_post(self, post: CtaState) -> bool {
        let pre = self.pre;
        let t = self.t;
        &&& post.threads[t].pc == self.next_pc()
        &&& post.threads[t].mem == pre.threads[t].mem
        &&& self.next_matches(post)
        &&& forall|u: int|
            0 <= u < self.ctx.n_threads() && u != t ==> #[trigger] post.packed_regs[u]
                == pre.packed_regs[u]
        &&& post == (CtaState {
            threads: post.threads,
            packed_regs: post.packed_regs,
            wgmma_unfenced_r: post.wgmma_unfenced_r,
            warp_branch_history: self.next_hist(CollectiveScope::Warp, pre.warp_branch_history),
            wg_branch_history: self.next_hist(CollectiveScope::Warpgroup, pre.wg_branch_history),
            ..pre
        })
    }

    pub open spec fn control(self) -> bool {
        let p = self.plan.pcs;
        let pc = self.pc();
        pc == p.init_bra_pc || pc == p.init_join_pc || pc == p.split_bra_pc || pc
            == p.prod_leader_bra_pc || pc == p.prod_hdr_pc || pc == p.prod_cond_bra_pc || pc
            == p.prod_wait_label_pc || pc == p.prod_wait_bra_pc || pc == p.prod_back_bra_pc || pc
            == p.prod_exit_label_pc || pc == p.prod_skip_label_pc || pc == p.prod_done_bra_pc || pc
            == p.done_label_pc
    }
}

proof fn lemma_pure_frame(s: Step, post: CtaState)
    requires
        s.valid(),
        s.runs(post),
        s.line() is Inst,
        !(s.line()->Inst_inst is MovF32),
        exists|out: WgSymFile| #[trigger]
            wg_step_sym_inst(
                s.plan.layout,
                wg_plan_epi_off(s.plan),
                wg_plan_c_param_id(s.plan),
                s.plan.sym_at@[s.pc()],
                s.line()->Inst_inst,
                out,
            ),
    ensures
        post.ideal_regs == s.pre.ideal_regs,
        post.wgmma_unfenced_f == s.pre.wgmma_unfenced_f,
        forall|u: int|
            0 <= u < s.ctx.n_threads() && u != s.t ==> #[trigger] post.packed_regs[u]
                == s.pre.packed_regs[u],
        post == (CtaState {
            threads: post.threads,
            packed_regs: post.packed_regs,
            wgmma_unfenced_r: post.wgmma_unfenced_r,
            ..s.pre
        }),
{
    lemma_thread(s);
    reveal(cta_step_single_thread);
    let t = s.t;
    let pre = s.pre;
    assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
    assert(pre.events.update(t, pre.events[t]) =~= pre.events);
    let inst = s.line()->Inst_inst;
    if inst is SmemBase || inst is LoadParamTensorMap {
    } else {
        assert(spec_step(s.ctx.lines(), s.ctx.members[t], pre.threads[t]) is Next);
        let f = pre.wgmma_unfenced_f;
        let w = t / 128;
        if 0 <= w < f.len() {
            assert(f[w].union(all_u32_set().filter(|id: u32| inst_touches_f(inst, id))) =~= f[w]);
            assert(f.update(w, f[w]) =~= f);
        }
        assert(mark_unfenced_f(pre.wgmma_unfenced_f, t, inst) == pre.wgmma_unfenced_f);
    }
}

proof fn lemma_pure(s: Step) -> (post: CtaState)
    requires
        s.valid(),
        s.local(),
        s.regular(),
        !s.control(),
    ensures
        s.runs(post),
        s.ordinary_post(post),
        s.line() is Inst,
        !(s.line()->Inst_inst is MbarrierWaitParity),
{
    let (ctx, plan, pre, t) = (s.ctx, s.plan, s.pre, s.t);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_thread(s);
    lemma_env(s);
    let pc = s.pc();
    let out = lemma_wg_prod_pure_line_at(&ctx.s, &ctx.p, &ctx.l, plan, pc);
    let post = lemma_wg_pure_step_cta(s.sym_ctx(), pre, plan.sym_at@[pc], out);
    if pc + 1 == plan.pcs.prod_hdr_pc {
        lemma_wg_loop_entry_matches(out, plan.sym_at@[pc + 1], s.env(), post.threads[t]);
    }
    lemma_pure_frame(s, post);
    post
}

proof fn lemma_control_target(s: Step)
    requires
        s.valid(),
        s.control(),
    ensures
        spec_step(s.ctx.lines(), s.ctx.members[s.t], s.pre.threads[s.t]) == StepOutcome::Next(
            spec_with_pc(s.pre.threads[s.t], s.next_pc()),
        ),
        match s.line() {
            FlatPtxLine::BranchIf { pred, negated, .. } => {
                &&& negated
                &&& !branch_controls_scope(s.ctx.lines(), s.pc(), CollectiveScope::Block)
                &&& if s.pc() == s.plan.pcs.split_bra_pc {
                    spec_current_p(s.pre.threads[s.t], pred) == Ok(true)
                } else {
                    !branch_controls_scope(s.ctx.lines(), s.pc(), CollectiveScope::Warp)
                        && !branch_controls_scope(s.ctx.lines(), s.pc(), CollectiveScope::Warpgroup)
                }
            },
            FlatPtxLine::Label { .. } | FlatPtxLine::Branch { .. } => s.pc()
                != s.plan.pcs.split_bra_pc,
            _ => false,
        },
{
    let (ctx, plan, pre, t) = (s.ctx, s.plan, s.pre, s.t);
    let p = plan.pcs;
    lemma_thread(s);
    lemma_env(s);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    let pc = s.pc();
    if let FlatPtxLine::BranchIf { pred, target_label, .. } = s.line() {
        if pc == p.prod_wait_bra_pc {
            let target = p.prod_wait_label_pc as nat;
            lemma_backward_branch_never_controls_scope(
                ctx.lines(),
                pc,
                target_label,
                target,
                CollectiveScope::Block,
            );
            lemma_backward_branch_never_controls_scope(
                ctx.lines(),
                pc,
                target_label,
                target,
                CollectiveScope::Warp,
            );
            lemma_backward_branch_never_controls_scope(
                ctx.lines(),
                pc,
                target_label,
                target,
                CollectiveScope::Warpgroup,
            );
        } else {
            reveal(WgSymFile::matches_thread);
            let val = plan.sym_at@[pc].p[pred.id as int].eval(s.env());
            assert(val is Some && pre.threads[t].p[pred.id as int] == val);
            if pc == p.split_bra_pc {
                assert(t / 128 == 0);
            }
        }
    }
}

proof fn lemma_control_matches(s: Step, post: CtaState)
    requires
        s.valid(),
        s.control(),
        post.threads[s.t] == spec_with_pc(s.pre.threads[s.t], s.next_pc()),
    ensures
        s.next_matches(post),
{
    let (ctx, plan, pre, t) = (s.ctx, s.plan, s.pre, s.t);
    let p = plan.pcs;
    lemma_thread(s);
    lemma_env(s);
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, plan);
    lemma_wg_prod_special_sites(&ctx.s, &ctx.p, &ctx.l, plan);
    let pc = s.pc();
    if pc < p.prod_exit_label_pc {
        let th = post.threads[t];
        let sym = plan.sym_at@[pc];
        assert(sym.matches_thread(s.env(), th)) by {
            reveal(WgSymFile::matches_thread);
        };
        if pc == p.prod_back_bra_pc {
            lemma_wg_loop_backedge_matches(
                sym,
                plan.sym_at@[p.prod_hdr_pc as int],
                s.env(),
                wg_eval_env(ctx, plan, t, s.iter() + 1),
                th,
            );
        } else if pc == p.init_bra_pc || pc == p.prod_wait_bra_pc {
            lemma_matches_subsumes(sym, plan.sym_at@[s.next_pc() as int], s.env(), th);
        }
    }
}

pub proof fn lemma_regular_step(s: Step) -> (post: CtaState)
    requires
        s.valid(),
        s.local(),
        s.regular(),
    ensures
        s.runs(post),
        s.ordinary_post(post),
        !(s.line() is Inst && s.line()->Inst_inst is MbarrierWaitParity),
{
    if s.control() {
        lemma_thread(s);
        lemma_control_target(s);
        let (pre, t) = (s.pre, s.t);
        let post = CtaState {
            threads: pre.threads.update(t, spec_with_pc(pre.threads[t], s.next_pc())),
            warp_branch_history: s.next_hist(CollectiveScope::Warp, pre.warp_branch_history),
            wg_branch_history: s.next_hist(CollectiveScope::Warpgroup, pre.wg_branch_history),
            ..pre
        };
        lemma_control_matches(s, post);
        assert(s.runs(post)) by {
            reveal(cta_step_single_thread);
            assert(pre.ideal_regs.update(t, pre.ideal_regs[t]) =~= pre.ideal_regs);
            assert(pre.events.update(t, pre.events[t]) =~= pre.events);
        };
        post
    } else {
        lemma_pure(s)
    }
}

} // verus!
