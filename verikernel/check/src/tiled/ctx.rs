//! Read-only ghost verification context bundles (`TiledVerifyCtx`,
//! `PipelineStepCtx`, `OnlineStepCtx`, `OnlineRowCtx`, `OnlineRowVecs`) and
//! opaque trace-state predicates shared across `tiled/{pipeline,online}/**`.
use super::online::dot_match::*;
use super::online::err::*;
use super::online::err_online::*;
use super::online::spec_types::*;
use super::pipeline::cta_common::*;
use super::pipeline::cta_inv::*;
use super::pipeline::plan::*;
use verikernel_model::counted_loop::*;
use verikernel_model::hardware::scalar::inner_product::scale;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::Placement;
use verikernel_model::launch::*;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;

verus! {

// ============================================================================
// 1. Grid-Level & Multi-Stage Pipeline Context Bundles
// ============================================================================
/// Read-only verification context for a full general-ABI CTA grid execution.
pub ghost struct TiledVerifyCtx {
    pub s: OpSpec,
    pub p: KernelProgram,
    pub l: CoreLaunch,
    pub inp: InputState,
    pub base: ThreadContext,
    pub mem: Map<int, int>,
    pub choices: spec_fn(nat, nat) -> int,
    pub svc: AsyncService,
}

impl TiledVerifyCtx {
    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        kernel_lines(&self.p)
    }

    pub open spec fn contexts(self) -> Seq<ThreadContext> {
        grid_contexts(&self.l, &self.inp, self.base, self.choices)
    }

    pub open spec fn ctas(self) -> nat {
        grid_ctas(&self.l, &self.inp)
    }

    pub open spec fn members(self, c: int) -> Seq<ThreadContext> {
        cta_members(&self.l, self.contexts(), c)
    }

    pub open spec fn place(self, c: int) -> Placement {
        (self.svc.placements)(c)
    }

    /// Opaque grid-binding well-formedness predicate isolating external
    /// `binding`, `grid_geometry`, and `async_service_configured` axioms.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& binding(&self.s, &self.l, &self.inp, self.base, self.mem)
        &&& grid_geometry(&self.s, &self.l, &self.inp)
        &&& async_service_configured(&self.l, &self.inp, self.svc)
    }
}

/// Read-only per-CTA execution context for multi-stage tensor-core pipelines,
/// collapsing the 10-argument `(s, p, l, inp, base, mem, choices, svc, plan, c)`
/// prefix into a single value.
pub ghost struct PipelineStepCtx {
    pub vc: TiledVerifyCtx,
    pub plan: PipelinePlan,
    pub c: int,
}

impl PipelineStepCtx {
    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        self.vc.lines()
    }

    pub open spec fn members(self) -> Seq<ThreadContext> {
        self.vc.members(self.c)
    }

    pub open spec fn ctx0(self) -> ThreadContext {
        self.members()[0]
    }

    pub open spec fn place(self) -> Placement {
        self.vc.place(self.c)
    }

    pub open spec fn num_iters(self) -> nat {
        (self.plan.cs.k_dim.eval(&self.vc.inp) / (self.plan.rl.tile_k as int)) as nat
    }

    /// Opaque per-CTA validity predicate bundling `plan.valid`, `vc.wf()`,
    /// and CTA index bounds `0 <= c < grid_ctas`.
    #[verifier::opaque]
    pub open spec fn valid_env(self) -> bool {
        &&& self.plan.valid(&self.vc.s, &self.vc.p, &self.vc.l, self.lines())
        &&& self.vc.wf()
        &&& 0 <= self.c < self.vc.ctas()
    }

    pub open spec fn common_inv(self, st: CtaState, g: PipeGhost) -> bool {
        pipe_common_inv(
            &self.vc.s,
            &self.vc.l,
            &self.vc.inp,
            self.vc.base,
            self.place(),
            self.lines(),
            self.members(),
            self.vc.mem,
            &self.plan,
            self.num_iters(),
            st,
            g,
        )
    }

    pub open spec fn cta_prefix(self, run: Seq<CtaState>) -> bool {
        cta_prefix(
            &self.vc.s,
            &self.vc.p,
            &self.vc.l,
            &self.vc.inp,
            self.vc.svc,
            self.c,
            self.members(),
            self.vc.mem,
            run,
        )
    }

    pub open spec fn cta_step(self, pre: CtaState, post: CtaState) -> bool {
        cta_step(
            &self.vc.s,
            &self.vc.l,
            &self.vc.inp,
            self.vc.svc,
            self.c,
            self.place(),
            self.lines(),
            self.members(),
            pre,
            post,
        )
    }

    pub open spec fn cta_safe(self, st: CtaState) -> bool {
        cta_state_safe(
            &self.vc.s,
            &self.vc.l,
            &self.vc.inp,
            self.vc.svc,
            self.c,
            self.place(),
            self.lines(),
            self.members(),
            st,
        )
    }

    pub open spec fn cta_ext(self, st: CtaState, ext: Seq<CtaState>) -> bool {
        cta_extension(
            &self.vc.s,
            &self.vc.l,
            &self.vc.inp,
            self.vc.svc,
            self.c,
            self.place(),
            self.lines(),
            self.members(),
            st,
            ext,
        )
    }
}

/// Pack/unpack helpers for `TiledVerifyCtx::wf` and `PipelineStepCtx::valid_env`.
pub proof fn lemma_pipeline_ctx_intro(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    svc: AsyncService,
    plan: &PipelinePlan,
    c: int,
) -> (pc: PipelineStepCtx)
    requires
        plan.valid(s, p, l, kernel_lines(p)),
        binding(s, l, inp, base, mem),
        grid_geometry(s, l, inp),
        async_service_configured(l, inp, svc),
        0 <= c < grid_ctas(l, inp),
    ensures
        pc.vc == (TiledVerifyCtx { s: *s, p: *p, l: *l, inp: *inp, base, mem, choices, svc }),
        pc.plan == *plan,
        pc.c == c,
        pc.valid_env(),
{
    let vc = TiledVerifyCtx { s: *s, p: *p, l: *l, inp: *inp, base, mem, choices, svc };
    let pc = PipelineStepCtx { vc, plan: *plan, c };
    reveal(TiledVerifyCtx::wf);
    reveal(PipelineStepCtx::valid_env);
    pc
}

pub proof fn lemma_pipeline_ctx_elim(pc: PipelineStepCtx)
    requires
        pc.valid_env(),
    ensures
        pc.plan.valid(&pc.vc.s, &pc.vc.p, &pc.vc.l, pc.lines()),
        binding(&pc.vc.s, &pc.vc.l, &pc.vc.inp, pc.vc.base, pc.vc.mem),
        grid_geometry(&pc.vc.s, &pc.vc.l, &pc.vc.inp),
        async_service_configured(&pc.vc.l, &pc.vc.inp, pc.vc.svc),
        0 <= pc.c < pc.vc.ctas(),
{
    reveal(PipelineStepCtx::valid_env);
    reveal(TiledVerifyCtx::wf);
}

// ============================================================================
// 2. Online Rescaled-Monoid Thread Execution & Row Context Bundles
// ============================================================================
/// Read-only thread execution prefix `(lines, ctx, init)` for single-step
/// operational trace lemmas.
pub ghost struct OnlineExecCtx {
    pub lines: Seq<FlatPtxLine>,
    pub ctx: ThreadContext,
    pub init: ThreadState,
}

/// Snapshot of one operational trace prefix `(k, st, iv, ev)`.
pub ghost struct OnlineTraceAt {
    pub k: nat,
    pub st: ThreadState,
    pub iv: IdealValues,
    pub ev: Seq<MemoryEvent>,
}

impl OnlineExecCtx {
    pub open spec fn trace_at(self, tr: OnlineTraceAt) -> bool {
        online_trace_at(self.lines, self.ctx, self.init, tr.k, tr.st, tr.iv, tr.ev)
    }
}

/// Read-only per-thread operational trace context for online rescaled-monoid
/// kernels, collapsing `(lines, ctx, init, view)` into one value.
pub ghost struct OnlineStepCtx {
    pub lines: Seq<FlatPtxLine>,
    pub ctx: ThreadContext,
    pub init: ThreadState,
    pub view: ThreadMemView,
}

impl OnlineStepCtx {
    pub open spec fn exec(self) -> OnlineExecCtx {
        OnlineExecCtx { lines: self.lines, ctx: self.ctx, init: self.init }
    }

    pub open spec fn trace_at(self, tr: OnlineTraceAt) -> bool {
        online_trace_at(self.lines, self.ctx, self.init, tr.k, tr.st, tr.iv, tr.ev)
    }
}

/// Read-only per-thread logical row coordinates for online rescaled-monoid
/// reductions, collapsing `(mask_kind, q_row, kv_head, i_val, comp)` into one value.
pub ghost struct OnlineRowCtx {
    pub mask_kind: MaskKind,
    pub q_row: int,
    pub kv_head: int,
    pub i_val: int,
    pub comp: int,
}

impl OnlineRowCtx {
    pub open spec fn in_bounds(self, view: ThreadMemView) -> bool {
        &&& self.mask_kind.well_formed()
        &&& 0 <= self.q_row < (view.batch_prod * view.heads * view.seq_len) as int
        &&& 0 <= self.kv_head < (view.batch_prod * view.kv_heads) as int
        &&& 0 <= self.i_val < view.seq_len as int
        &&& 0 <= self.comp < 128
    }
}

/// Read-only per-row sequence & numeric envelope context for `err_online` /
/// `err_step` / `tc_step` proofs.
pub ghost struct OnlineRowVecs {
    pub arch: TargetArch,
    pub seq_len: int,
    pub t_max: u32,
    pub dots: Seq<real>,
    pub scores: Seq<int>,
    pub active: Seq<bool>,
    pub v_words: Seq<int>,
}

impl OnlineRowVecs {
    pub open spec fn samples(self) -> Samples {
        make_samples(self.dots, self.active, self.v_words)
    }

    pub open spec fn inv(
        self,
        t: int,
        k: int,
        m_word: int,
        num: int,
        mass: int,
        mass_ge_one: bool,
    ) -> bool {
        online_acc_inv(
            self.arch,
            self.seq_len,
            self.t_max,
            self.samples(),
            t,
            k,
            m_word,
            num,
            mass,
            mass_ge_one,
        )
    }

    #[verifier::opaque]
    pub open spec fn valid(self) -> bool {
        &&& 0 < self.seq_len <= 65536
        &&& self.t_max <= 64
        &&& self.dots.len() == self.seq_len && self.scores.len() == self.seq_len
            && self.active.len() == self.seq_len && self.v_words.len() == self.seq_len
        &&& exists|j: int| 0 <= j < self.seq_len && self.active[j]
        &&& forall|j: int|
            0 <= j < self.seq_len ==> #[trigger] scale::scaled(self.dots[j], self.scores[j])
        &&& forall|j: int|
            0 <= j < self.seq_len ==> Storage::F32.finite(#[trigger] self.v_words[j]) && abs(
                Storage::F32.decode(self.v_words[j]),
            ) <= 1real
    }
}

/// Opaque operational trace-prefix predicate isolating external `next_prefix`,
/// `spec_trace_state_after`, `ideal_after`, `spec_collect_trace_events`, and
/// `spec_state_well_formed` axioms from `tiled/online/**` loop proofs.
#[verifier::opaque]
pub open spec fn online_trace_at(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    st: ThreadState,
    iv: IdealValues,
    ev: Seq<MemoryEvent>,
) -> bool {
    &&& next_prefix(lines, ctx, init, k, st)
    &&& spec_trace_state_after(lines, ctx, init, k) == st
    &&& ideal_after(lines, ctx, init, k) == Some(iv)
    &&& spec_collect_trace_events(lines, ctx, init, k) == ev
    &&& spec_state_well_formed(st)
}

pub proof fn lemma_online_trace_at_intro(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    st: ThreadState,
    iv: IdealValues,
    ev: Seq<MemoryEvent>,
)
    requires
        next_prefix(lines, ctx, init, k, st),
        spec_trace_state_after(lines, ctx, init, k) == st,
        ideal_after(lines, ctx, init, k) == Some(iv),
        spec_collect_trace_events(lines, ctx, init, k) == ev,
        spec_state_well_formed(st),
    ensures
        online_trace_at(lines, ctx, init, k, st, iv, ev),
{
    reveal(online_trace_at);
}

pub proof fn lemma_online_trace_at_elim(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    k: nat,
    st: ThreadState,
    iv: IdealValues,
    ev: Seq<MemoryEvent>,
)
    requires
        online_trace_at(lines, ctx, init, k, st, iv, ev),
    ensures
        next_prefix(lines, ctx, init, k, st),
        spec_trace_state_after(lines, ctx, init, k) == st,
        ideal_after(lines, ctx, init, k) == Some(iv),
        spec_collect_trace_events(lines, ctx, init, k) == ev,
        spec_state_well_formed(st),
{
    reveal(online_trace_at);
}

} // verus!
