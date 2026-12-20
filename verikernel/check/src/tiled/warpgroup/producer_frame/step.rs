//! Facts shared by the instruction witnesses and the preservation proofs.
use super::super::plan_geo::*;
use super::super::slot_ownership::tma_helpers::*;
use super::super::sym::*;
use super::super::sym_sound::*;
use super::pcs_facts::*;
use super::*;
use crate::model_proofs::operational_step::lemma_step_result_well_formed;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::operational::*;

verus! {

pub ghost struct Step {
    pub ctx: WgCtx,
    pub plan: WgPlan,
    pub pre: CtaState,
    pub g: WgGhost,
    pub t: int,
}

impl Step {
    pub open spec fn pc(self) -> int {
        self.pre.threads[self.t].pc as int
    }

    pub open spec fn line(self) -> FlatPtxLine {
        self.ctx.lines()[self.pc()]
    }

    pub open spec fn iter(self) -> nat {
        if self.g.bar_done {
            self.g.prod_iter[self.t]
        } else {
            0
        }
    }

    pub open spec fn env(self) -> WgEvalEnv {
        wg_eval_env(self.ctx, self.plan, self.t, self.iter())
    }

    pub open spec fn sym_ctx(self) -> WgSymStepCtx {
        let ctx = self.ctx;
        WgSymStepCtx {
            s: ctx.s,
            l: ctx.l,
            inp: ctx.inp,
            place: ctx.place(),
            lines: ctx.lines(),
            contexts: ctx.members,
            env: self.env(),
            c_param_id: wg_plan_c_param_id(self.plan),
            t: self.t,
        }
    }

    pub open spec fn valid(self) -> bool {
        let ctx = self.ctx;
        &&& ctx.wf()
        &&& wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, self.plan)
        &&& wg_cta_inv(ctx, self.plan, self.pre, self.g)
        &&& 0 <= self.t < ctx.n_threads()
        &&& is_prologue_or_producer_thread(self.plan, self.g, self.t)
    }

    pub open spec fn runs(self, post: CtaState) -> bool {
        let ctx = self.ctx;
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            self.pre,
            post,
            self.t,
        )
    }

    pub open spec fn local(self) -> bool {
        let p = self.plan.pcs;
        &&& self.pc() != p.bar_sync_pc as int
        &&& self.pc() != p.prod_dec_pc as int
        &&& self.pc() != p.ret_pc as int
    }

    pub open spec fn regular(self) -> bool {
        let p = self.plan.pcs;
        let pc = self.pc();
        &&& !(p.init_bra_pc < pc <= p.init_fence_pc && (wg_is_ring_init_pc(self.plan, pc) || pc
            == p.init_fence_pc as int || match self.plan.epilogue {
            super::super::WgEpiloguePlan::TmaStoreS2g { epi_bar_init_pc, .. } => pc
                == epi_bar_init_pc as int,
            _ => false,
        }))
        &&& pc != p.prod_wait_pc as int
        &&& !(p.prod_tma_a_pc <= pc <= p.prod_tx_pc)
    }
}

/// Extract only the active thread's control and register facts.
pub proof fn lemma_thread(s: Step)
    requires
        s.valid(),
    ensures
        s.pc() < s.ctx.lines().len(),
        s.g.bar_done == (s.pc() > s.plan.pcs.bar_sync_pc),
        ({
            let p = s.plan.pcs;
            let pc = s.pc();
            &&& pc <= p.prod_done_bra_pc || pc == p.done_label_pc || pc == p.ret_pc
            &&& (p.init_bra_pc < pc < p.init_join_pc ==> s.t == 0)
            &&& (p.prod_leader_bra_pc < pc < p.prod_skip_label_pc ==> s.t == 0)
            &&& (pc < p.prod_hdr_pc ==> s.iter() == 0)
            &&& (p.prod_cond_bra_pc < pc <= p.prod_back_bra_pc ==> s.iter() < s.plan.layout.trips())
            &&& s.iter() <= s.plan.layout.trips()
            &&& (pc < p.prod_exit_label_pc ==> s.plan.sym_at@[pc].matches_thread(
                s.env(),
                s.pre.threads[s.t],
            ))
            &&& (pc == p.prod_wait_bra_pc ==> {
                let pred = wg_wait_pred(s.ctx.lines(), p.prod_wait_pc);
                pred.id < s.pre.threads[s.t].p.len() && s.pre.threads[s.t].p[pred.id as int] is Some
            })
        }),
        cta_state_shapes(s.pre, s.ctx.n_threads()),
        cta_threads_well_formed(s.pre),
        forall|i: int|
            0 <= i < s.pre.pending_wgmmas.len() ==> (#[trigger] s.pre.pending_wgmmas[i]).warpgroup
                != (s.t / 128) as nat,
{
    let ctx = s.ctx;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, s.plan);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_prod_inv);
    if s.g.bar_done {
        assert(s.t / 128 == 0);
    }
}

pub proof fn lemma_env(s: Step)
    requires
        s.valid(),
    ensures
        s.sym_ctx().wf(s.pre),
        s.env().tid() == s.t,
{
    let ctx = s.ctx;
    lemma_thread(s);
    lemma_wg_n_threads(ctx, s.plan);
    lemma_wg_plan_env_valid(ctx, s.plan, s.t, s.iter());
    if let Some(pid) = wg_plan_c_param_id(s.plan) {
        reveal(wg_plan_valid);
        reveal(wg_layout_valid);
        reveal(WgCtx::wf);
        reveal(binding);
        assert(ctx.base.params_u64.dom().contains(pid));
    }
}

pub proof fn lemma_local(s: Step, post: CtaState)
    requires
        s.runs(post),
        s.ctx.wf(),
        wg_plan_valid(&s.ctx.s, &s.ctx.p, &s.ctx.l, s.plan),
    ensures
        0 <= s.t < s.ctx.n_threads(),
        s.local(),
{
    let ctx = s.ctx;
    lemma_wg_pcs_order(&ctx.s, &ctx.p, &ctx.l, s.plan);
    reveal(cta_step_single_thread);
    let p = s.plan.pcs;
    if s.pc() == p.bar_sync_pc as int || s.pc() == p.prod_dec_pc as int || s.pc()
        == p.ret_pc as int {
        assert(!(spec_step(ctx.lines(), ctx.members[s.t], s.pre.threads[s.t]) is Next));
    }
}

/// Waits can report either ready or retry. All other single-thread steps are deterministic.
pub proof fn lemma_unique(s: Step, a: CtaState, b: CtaState)
    requires
        s.runs(a),
        s.runs(b),
        !(s.line() is Inst && s.line()->Inst_inst is MbarrierWaitParity),
    ensures
        a == b,
{
    reveal(cta_step_single_thread);
    match s.line() {
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::SmemBase { .. }
            | KernelInst::LoadParamTensorMap { .. }
            | KernelInst::TmaLoadG2S { .. }
            | KernelInst::TmaStoreS2G { .. }
            | KernelInst::BulkCommitGroup
            | KernelInst::BulkWaitGroup { .. }
            | KernelInst::MbarrierInit { .. }
            | KernelInst::MbarrierArrive { .. }
            | KernelInst::MbarrierArriveExpectTx { .. }
            | KernelInst::FenceMbarrierInitReleaseCluster
            | KernelInst::FenceProxyAsyncSharedCta
            | KernelInst::CvtRnBf16x2F32 { .. } => {
                assert(!(spec_step(s.ctx.lines(), s.ctx.members[s.t], s.pre.threads[s.t]) is Next));
            },
            _ => {},
        },
        _ => {},
    }
}

pub proof fn lemma_thread_shape(s: Step, post: CtaState)
    requires
        s.valid(),
        s.runs(post),
    ensures
        cta_threads_well_formed(post),
        cta_state_shapes(post, s.ctx.n_threads()),
        spec_same_register_shape(s.pre.threads[s.t], post.threads[s.t]),
        forall|u: int|
            0 <= u < s.ctx.n_threads() && u != s.t ==> (#[trigger] post.threads[u])
                == s.pre.threads[u],
{
    lemma_thread(s);
    let (ctx, pre, t) = (s.ctx, s.pre, s.t);
    lemma_single_thread_step_frame(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        pre,
        post,
        t,
    );
    let th = pre.threads[t];
    assert(spec_state_well_formed(th));
    lemma_step_result_well_formed(ctx.lines(), ctx.members[t], th);
    reveal(cta_step_single_thread);
    if let FlatPtxLine::Inst { inst: KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } } = s.line() {
        if let (Ok(hi), Ok(lo)) = (spec_current_f(th, hi_f), spec_current_f(th, lo_f)) {
            let profile = verikernel_model::hardware::scalar::cvt_rn_bf16x2_f32(
                ctx.members[t].target_arch,
                hi,
                lo,
            );
            if let Ok(word) = scalar::spec_resolve_scalar(
                profile,
                (ctx.members[t].scalar_choices)(th.scalar_ordinal),
            ) {
                assert(0 <= word < 4294967296);
            }
        }
    }
    assert(spec_state_well_formed(post.threads[t]));
    assert forall|u: int| 0 <= u < post.threads.len() implies #[trigger] spec_state_well_formed(
        post.threads[u],
    ) by {
        assert(spec_state_well_formed(pre.threads[u]));
    }
}

/// Supply a concrete successor for safety or recover the ghost state of
/// the supplied successor. Only a parity wait has two possible outcomes.
pub proof fn lemma_single(s: Step, actual: Option<CtaState>) -> (res: (CtaState, WgGhost))
    requires
        s.valid(),
        s.local(),
        actual is Some ==> s.runs(actual->Some_0),
    ensures
        s.runs(res.0),
        actual is Some ==> res.0 == actual->Some_0,
        wg_cta_inv(s.ctx, s.plan, res.0, res.1),
{
    let (post, g2) = if !s.g.bar_done {
        (prologue::lemma_prologue(s), s.g)
    } else if s.regular() {
        let post = regular::lemma_regular_step(s);
        (post, advance::lemma_advance(s, post))
    } else if s.pc() == s.plan.pcs.prod_wait_pc {
        return (wait::lemma_wait(s, actual), s.g);
    } else {
        active::lemma_transfer(s)
    };
    if let Some(next) = actual {
        lemma_unique(s, post, next);
    }
    (post, g2)
}

} // verus!
