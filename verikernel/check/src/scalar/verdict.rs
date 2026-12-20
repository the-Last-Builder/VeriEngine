//! Executable decision boundary. Only the verified pass path can construct
//! a bound kernel. Decoding, lowering and replay alone do not authorize it.
use super::guidance::{Guide, Work};
use super::truth::*;
use super::{assembly, ledger, refutation};
use super::{
    coverage, disagreement, outputs, prepare, replay, spacing, LowerError, PrepareError, Prepared,
};
use crate::advice;
use crate::model_proofs::geometry::core::*;
use crate::operands::{OperandError, OperandIssue};
use verikernel_format::encoding_lemmas::*;
use verikernel_format::hint::{Guidance, Hints};
use verikernel_format::{emit::EmitError, launch::*, operator::*, program::*, WireError};
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::geometry::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{grid::*, *};
use verikernel_model::theorems::*;
use verimath_check::graph::{domain::*, *};
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Access, OpSpec};
use vstd::prelude::*;

verus! {

/// The independent specification, launch and execution obligations all
/// hold for the same objects that supply the complete emitted PTX bytes.
pub open spec fn certified(s: Seq<u8>, p: Seq<u8>, l: Seq<u8>, ptx: Seq<u8>) -> bool {
    exists|spec: OpSpec, program: KernelProgram, launch: CoreLaunch|
        #![trigger canonical_spec(spec, s), canonical_program(program, p), canonical_launch(launch, l)]
        {
            &&& canonical_spec(spec, s)
            &&& canonical_program(program, p)
            &&& canonical_launch(launch, l)
            &&& kernel_satisfies_spec(&spec, &program, &launch)
            &&& spec_ptx_refines_program(launch, program, ptx)
        }
}

pub open spec fn violated(s: Seq<u8>, p: Seq<u8>, l: Seq<u8>, w: Violation) -> bool {
    exists|spec: OpSpec, program: KernelProgram, launch: CoreLaunch|
        #![trigger canonical_spec(spec, s), canonical_program(program, p), canonical_launch(launch, l)]
        {
            &&& canonical_spec(spec, s)
            &&& canonical_program(program, p)
            &&& canonical_launch(launch, l)
            &&& w.refutes(&spec, &program, &launch)
        }
}

/// A capability for one exact submission. Input lifetimes prevent mutation
/// of its three frames. There is no constructor accepting a verdict or hash.
pub struct CheckedKernel<'a> {
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
    ptx: Vec<u8>,
}

impl<'a> CheckedKernel<'a> {
    pub closed spec fn bytes(&self) -> Seq<u8> {
        self.ptx@
    }

    pub closed spec fn bound_to(&self, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>) -> bool {
        &&& self.s@ == s
        &&& self.p@ == p
        &&& self.l@ == l
        &&& certified(s, p, l, self.ptx@)
    }

    /// Canonical bytes, not a cubin or a statement about the assembler.
    pub fn emit(&self) -> (bytes: &[u8])
        ensures
            forall|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                self.bound_to(s, p, l) ==> certified(s, p, l, bytes@),
    {
        self.ptx.as_slice()
    }

    pub fn frames(&self) -> (t: (&'a [u8], &'a [u8], &'a [u8]))
        ensures
            forall|s: Seq<u8>, p: Seq<u8>, l: Seq<u8>| #[trigger]
                self.bound_to(s, p, l) ==> t.0@ == s && t.1@ == p && t.2@ == l,
    {
        (self.s, self.p, self.l)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pending {
    Preparation(PrepareError),
    Execution(replay::Stop),
    PartialWarp { width: u32 },
    Warp { first_thread: u64, stop: replay::Stop },
    Thread { thread: u64, stop: replay::Stop },
    ThreadLedger { thread: u64 },
    GridInOut { buffer: usize },
    Collision { thread: u64, cell: Cell },
    Coverage(coverage::Gap),
    Output(outputs::Issue),
}

pub enum Verdict<'a> {
    Pass(CheckedKernel<'a>),
    Fail(Violation),
    Invalid(PrepareError),
    Inconclusive(Pending),
}

fn unsupported(e: PrepareError) -> bool {
    match e {
        PrepareError::WorkLimit(_)
        | PrepareError::Spec(WireError::Capacity)
        | PrepareError::Program(WireError::Capacity)
        | PrepareError::Launch(WireError::Capacity)
        | PrepareError::Graph(GraphError::NodeCapacity)
        | PrepareError::SymbolicDomain(super::symbolic_domain::SymbolicDomainError::Unsupported)
        | PrepareError::UnsupportedDomain
        | PrepareError::UnsupportedLabels => true,
        PrepareError::Lower(
            issue,
        ) => matches!(issue,
            LowerError::UnsupportedBlock { .. } | LowerError::UnsupportedGrid { .. }
            | LowerError::UnsupportedSharedMemory | LowerError::UnsupportedTensorMaps
            | LowerError::BodyCapacity | LowerError::UnsupportedOpcode { .. }
            | LowerError::Emit(EmitError::NestingLimit | EmitError::LabelSpaceExhausted)
            | LowerError::Operand(OperandError { code: OperandIssue::UnsupportedArchFeature | OperandIssue::UnsupportedInstructionPattern | OperandIssue::UnprovedConstant, .. })),
        _ => false,
    }
}

// Confirm a concrete violation only after validating *all* reference outputs,
// including those beyond the first mismatch. The comparison itself is no witness.
fn counterexample(k: &Prepared, r: &replay::Run, miss: outputs::Miss) -> (w: Option<Violation>)
    requires
        spec_valid(&k.contract),
        miss.projected(&k.contract),
        indexed(&k.contract, k.outputs@),
        static_f32(&k.contract),
        numerics_well_formed(&k.contract),
        unit_launch_valid(&k.contract, &k.launch),
        kernel_program_valid(&k.program, &k.launch),
        r.returned(&k.contract, &k.program, &k.launch, single_thread_coords()),
        coverage::covered(&k.contract, r.writes@),
    ensures
        w is Some ==> w->Some_0.refutes(&k.contract, &k.program, &k.launch),
{
    proof {
        lemma_single_thread_launch(&k.contract, &k.program, &k.launch);
    }
    let s = &k.contract;
    let output = miss.output;
    let cell = miss.cell;
    if disagreement::differs(Some(miss.reference), s, output, cell, &r.writes, &r.values) {
        proof {
            lemma_disagreement(s, &k.program, &k.launch, r, output as int, cell);
        }
        return Some(Violation::IdealAtZero { output, cell, steps: r.steps });
    }
    if spacing::excludes(Some(miss.reference), s, output, cell) {
        proof {
            lemma_impossible(s, &k.program, &k.launch, output as int, cell);
        }
        return Some(Violation::NoWordAtOne { output, cell });
    }
    None
}

/// Feedback is diagnostic only. Neither a row count nor a caller-created
/// report can be used to construct a CheckedKernel.
pub struct Report<'a> {
    pub verdict: Verdict<'a>,
    pub work: Work,
}

impl<'a> Verdict<'a> {
    pub open spec fn justified(&self, s: Seq<u8>, p: Seq<u8>, l: Seq<u8>) -> bool {
        match self {
            Self::Pass(k) => k.bound_to(s, p, l) && certified(s, p, l, k.bytes()),
            Self::Fail(w) => violated(s, p, l, *w),
            _ => true,
        }
    }
}

// This rule derives read/write exclusion from access roles. A required
// load journal for InOut must not be approximated by a store ledger.
fn inout_buffer(s: &OpSpec) -> (found: Option<usize>)
    ensures
        found is None ==> forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
{
    let mut b = 0;
    while b < s.effects.access.len()
        invariant
            b <= s.effects.access.len(),
            forall|i: int| 0 <= i < b ==> #[trigger] access_at(s, i) != Some(Access::InOut),
        decreases s.effects.access.len() - b,
    {
        if matches!(s.effects.access[b], Access::InOut) {
            return Some(b);
        }
        b += 1;
    }
    None
}

proof fn lemma_zero_binding(s: &OpSpec, l: &CoreLaunch)
    requires
        spec_valid(s),
        static_vectors(s),
        unshared_abi_valid(s, l),
    ensures
        exists|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, &vector_zero_input(s), l.params@, base, mem),
{
    hide(cells::binding);
    lemma_vector_nonempty(s);
    let inp = vector_zero_input(s);
    lemma_realization(s, l, &inp);
    let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
        kernel_binding(s, l, &inp, base, mem);
    assert(cells::binding(s, &inp, l.params@, base, mem));
}

proof fn lemma_collision(k: &Prepared, cell: Cell, thread: nat)
    requires
        spec_valid(&k.contract),
        static_vectors(&k.contract),
        unshared_abi_valid(&k.contract, &k.launch),
        grid_geometry(&k.launch),
        kernel_program_valid(&k.program, &k.launch),
        !has_joint_site(kernel_lines(&k.program)),
        grid_register_budget(&k.program, &k.launch),
        ledger::collision(&k.contract, &k.program, &k.launch, cell, thread),
    ensures
        refutation::duplicate(&k.contract, &k.program, &k.launch, cell, thread),
        !kernel_satisfies_spec(&k.contract, &k.program, &k.launch),
{
    hide(replay::Run::returned);
    hide(refutation::duplicate);
    hide(kernel_satisfies_spec);
    let (s, p, l) = (&k.contract, &k.program, &k.launch);
    lemma_zero_binding(s, l);
    let later = choose|r: replay::Run| #[trigger]
        r.returned(s, p, l, thread_coords(l, thread)) && r.writes@.contains(cell);
    let (u, earlier) = choose|u: nat, r: replay::Run|
        u < thread && #[trigger] r.returned(s, p, l, thread_coords(l, u)) && r.writes@.contains(
            cell,
        );
    refutation::lemma_duplicate(s, p, l, cell, thread, u, &earlier, &later);
}

proof fn lemma_missing(k: &Prepared, data: &ledger::Ledger, cell: Cell)
    requires
        spec_valid(&k.contract),
        static_vectors(&k.contract),
        unshared_abi_valid(&k.contract, &k.launch),
        grid_geometry(&k.launch),
        kernel_program_valid(&k.program, &k.launch),
        !has_joint_site(kernel_lines(&k.program)),
        grid_register_budget(&k.program, &k.launch),
        coverage::required(&k.contract, cell),
        !data.writes@.contains(cell),
        exists|runs: Seq<replay::Run>| #[trigger]
            ledger::joined(&k.contract, &k.program, &k.launch, runs, data.writes@, data.values@),
    ensures
        refutation::omitted(&k.contract, &k.program, &k.launch, cell),
        !kernel_satisfies_spec(&k.contract, &k.program, &k.launch),
{
    hide(replay::Run::returned);
    hide(refutation::omitted);
    hide(kernel_satisfies_spec);
    let (s, p, l) = (&k.contract, &k.program, &k.launch);
    lemma_zero_binding(s, l);
    let runs = choose|runs: Seq<replay::Run>| #[trigger]
        ledger::joined(s, p, l, runs, data.writes@, data.values@);
    assert forall|t: int| 0 <= t < runs.len() implies {
        &&& (#[trigger] runs[t]).returned(s, p, l, thread_coords(l, t as nat))
        &&& !runs[t].writes@.contains(cell)
    } by {
        if runs[t].writes@.contains(cell) {
            assert(data.writes@.contains(cell));
        }
    }
    refutation::lemma_omitted(s, p, l, cell, runs);
}

fn accept<'a>(s: &'a [u8], p: &'a [u8], l: &'a [u8], k: Prepared) -> (result: Verdict<'a>)
    requires
        k.bound(s@, p@, l@),
        kernel_satisfies_spec(&k.contract, &k.program, &k.launch),
    ensures
        result.justified(s@, p@, l@),
{
    assert(certified(s@, p@, l@, k.ptx@));
    Verdict::Pass(CheckedKernel { s, p, l, ptx: k.ptx })
}

fn try_indexed(k: &Prepared, guide: &mut Guide) -> (ok: bool)
    requires
        indexed(&k.contract, k.outputs@),
        numerics_well_formed(&k.contract),
        static_vectors(&k.contract),
        kernel_abi_valid(&k.contract, &k.program, &k.launch),
        grid_geometry(&k.launch),
        k.threads == grid_threads(&k.launch),
        grid_register_budget(&k.program, &k.launch),
        kernel_program_valid(&k.program, &k.launch),
        spec_ast_refines_program(k.launch, k.program, k.module),
        k.module.lines@ == kernel_lines(&k.program),
        k.jumps.bound(k.module.lines@),
        old(guide).sound(&k.contract),
    ensures
        final(guide).sound(&k.contract),
        ok ==> kernel_satisfies_spec(&k.contract, &k.program, &k.launch),
{
    if k.jumps.joint() || k.jumps.cta() {
        return false;
    }
    if inout_buffer(&k.contract).is_some() {
        return false;
    }
    if replay::normalized::check(k, guide) {
        return true;
    }
    proof {
        lemma_ast_refines_labels_unique_and_scoped(k.launch, k.program, k.module);
    }
    let Ok((stores, steps)) = replay::coordinate::run(k, guide) else {
        return false;
    };
    if !outputs::coordinate::check_sym(guide, &k.contract, &k.outputs, &stores, k.threads) {
        return false;
    }
    proof {
        assert(outputs::coordinate::assembled_sym(&k.contract, stores@, k.threads, steps@));
        assembly::lemma_images(
            &k.contract,
            &k.program,
            &k.launch,
            super::image::coordinate::sym_runs(stores@, k.threads, steps@),
            outputs::coordinate::sym_cells(stores@, k.threads),
            outputs::coordinate::sym_floats(stores@, k.threads),
        );
    }
    true
}

fn decide_indexed<'a>(
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
    k: Prepared,
    guide: &mut Guide,
) -> (result: Verdict<'a>)
    requires
        k.bound(s@, p@, l@),
        old(guide).sound(&k.contract),
    ensures
        result.justified(s@, p@, l@),
{
    if k.jumps.joint() || k.jumps.cta() {
        return Verdict::Inconclusive(
            Pending::Preparation(PrepareError::WorkLimit(super::Limit::Projection)),
        );
    }
    if let Some(buffer) = inout_buffer(&k.contract) {
        return Verdict::Inconclusive(Pending::GridInOut { buffer });
    }
    if replay::normalized::check(&k, guide) {
        return accept(s, p, l, k);
    }
    proof {
        lemma_ast_refines_labels_unique_and_scoped(k.launch, k.program, k.module);
    }
    let (stores, steps) = match replay::coordinate::run(&k, guide) {
        Ok(projection) => projection,
        Err(e) => return Verdict::Inconclusive(Pending::Execution(e)),
    };
    if !outputs::coordinate::check_sym(guide, &k.contract, &k.outputs, &stores, k.threads) {
        return Verdict::Inconclusive(Pending::Output(outputs::Issue::Unsupported));
    }
    proof {
        assert(outputs::coordinate::assembled_sym(&k.contract, stores@, k.threads, steps@));
        assembly::lemma_images(
            &k.contract,
            &k.program,
            &k.launch,
            super::image::coordinate::sym_runs(stores@, k.threads, steps@),
            outputs::coordinate::sym_cells(stores@, k.threads),
            outputs::coordinate::sym_floats(stores@, k.threads),
        );
    }
    accept(s, p, l, k)
}

fn decide_grid<'a>(
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
    k: Prepared,
    guide: &mut Guide,
) -> (result: Verdict<'a>)
    requires
        k.bound(s@, p@, l@),
        old(guide).sound(&k.contract),
    ensures
        result.justified(s@, p@, l@),
{
    let joint = k.jumps.joint();
    let result = if joint {
        if k.launch.block[0] % 32 != 0 {
            return Verdict::Inconclusive(Pending::PartialWarp { width: k.launch.block[0] });
        }
        if k.jumps.cta() {
            ledger::block::collect(guide, &k)
        } else {
            ledger::group::collect(guide, &k)
        }
    } else {
        ledger::collect(guide, &k, k.threads)
    };
    let data = match result {
        Ok(data) => data,
        Err(ledger::Error::Replay { thread, stop }) => {
            if !joint && matches!(stop, replay::Stop::Budget { .. }) && try_indexed(&k, guide) {
                return accept(s, p, l, k);
            }
            return Verdict::Inconclusive(
                if joint {
                    Pending::Warp { first_thread: thread, stop }
                } else {
                    Pending::Thread { thread, stop }
                },
            );
        },
        Err(ledger::Error::Inconsistent { thread }) => return Verdict::Inconclusive(
            Pending::ThreadLedger { thread },
        ),
        Err(ledger::Error::Collision { thread, cell }) => {
            if joint || !outputs::valid(guide, &k.contract, &k.outputs, k.max_cells) {
                return Verdict::Inconclusive(Pending::Collision { thread, cell });
            }
            let w = Violation::DuplicateStore { cell, thread };
            proof {
                lemma_collision(&k, cell, thread as nat);
                assert(violated(s@, p@, l@, w));
            }
            return Verdict::Fail(w);
        },
    };
    if let Err(gap) = coverage::complete(&k.contract, &data.writes) {
        if let coverage::Gap::Missing(cell) = gap {
            if !joint && outputs::valid(guide, &k.contract, &k.outputs, k.max_cells) {
                let w = Violation::MissingGridStore { cell };
                proof {
                    lemma_missing(&k, &data, cell);
                    assert(violated(s@, p@, l@, w));
                }
                return Verdict::Fail(w);
            }
        }
        return Verdict::Inconclusive(Pending::Coverage(gap));
    }
    if let Some(buffer) = inout_buffer(&k.contract) {
        return Verdict::Inconclusive(Pending::GridInOut { buffer });
    }
    if let Err(issue) = outputs::check(guide, &k.contract, &k.outputs, &data.writes, &data.values) {
        return Verdict::Inconclusive(Pending::Output(issue));
    }
    proof {
        assembly::lemma_satisfied(&k.contract, &k.program, &k.launch, data.writes@, data.values@);
    }
    accept(s, p, l, k)
}

fn decide<'a>(s: &'a [u8], p: &'a [u8], l: &'a [u8], k: Prepared, guide: &mut Guide) -> (result:
    Verdict<'a>)
    requires
        k.bound(s@, p@, l@),
        old(guide).sound(&k.contract),
    ensures
        result.justified(s@, p@, l@),
{
    if matches!(k.replay, super::ReplayPlan::Indexed) {
        return decide_indexed(s, p, l, k, guide);
    }
    if k.threads != 1 || k.jumps.joint() {
        return decide_grid(s, p, l, k, guide);
    }
    proof {
        lemma_grid_threads(&k.launch);
        assert(unit_launch(&k.launch));
    }
    let r = match replay::replay(guide, &k, replay::unit_coords(), k.fetch_limit) {
        Ok(r) => r,
        Err(e) => {
            if matches!(e, replay::Stop::Budget { .. }) && try_indexed(&k, guide) {
                return accept(s, p, l, k);
            }
            return Verdict::Inconclusive(Pending::Execution(e));
        },
    };
    if let Err(gap) = coverage::complete(&k.contract, &r.writes) {
        if let coverage::Gap::Missing(cell) = gap {
            if outputs::valid(guide, &k.contract, &k.outputs, k.max_cells) {
                let w = Violation::MissingStore { cell, steps: r.steps };
                proof {
                    lemma_missing_store(&k.contract, &k.program, &k.launch, &r, cell);
                    assert(violated(s@, p@, l@, w));
                }
                return Verdict::Fail(w);
            }
        }
        return Verdict::Inconclusive(Pending::Coverage(gap));
    }
    match outputs::check_unit(guide, &k.contract, &k.outputs, &r.writes, &r.values) {
        Ok(None) => {},
        Err(issue) => return Verdict::Inconclusive(Pending::Output(issue)),
        Ok(Some(miss)) => {
            if let Some(w) = counterexample(&k, &r, miss) {
                assert(violated(s@, p@, l@, w));
                return Verdict::Fail(w);
            }
            return Verdict::Inconclusive(Pending::Output(miss.issue()));
        },
    }
    proof {
        lemma_satisfied(&k.contract, &k.program, &k.launch, &r);
    }
    accept(s, p, l, k)
}

fn try_tiled<'a>(s: &'a [u8], p: &'a [u8], l: &'a [u8], v: Verdict<'a>) -> (out: Verdict<'a>)
    requires
        v.justified(s@, p@, l@),
    ensures
        out.justified(s@, p@, l@),
{
    if let Verdict::Inconclusive(_) = v {
        if let Some(ptx) = crate::tiled::try_verify(s, p, l) {
            return Verdict::Pass(CheckedKernel { s, p, l, ptx });
        }
    }
    v
}

/// Check the three authoritative frames. Suggestions borrow independently:
/// removing or dropping them never changes the bytes bound into a success.
pub fn verify<'a>(s: &'a [u8], p: &'a [u8], l: &'a [u8], hints: Option<&Hints>) -> (report: Report<
    'a,
>)
    ensures
        report.verdict.justified(s@, p@, l@),
{
    let k = match prepare(s, p, l) {
        Ok(k) => k,
        Err(e) => {
            let verdict = if unsupported(e) {
                Verdict::Inconclusive(Pending::Preparation(e))
            } else {
                Verdict::Invalid(e)
            };
            return Report { verdict: try_tiled(s, p, l, verdict), work: Work::empty() };
        },
    };
    let plan = advice::plan(s, p, l, hints, &k.contract, &k.program);
    let mut guide = Guide::new(plan);
    let verdict = try_tiled(s, p, l, decide(s, p, l, k, &mut guide));
    Report { verdict, work: guide.finish() }
}

/// Check the three authoritative frames with extended 3-primitive advisory guidance.
/// Guidance is strictly erasable: removing or mutating it never alters `(S, P, L)` or PTX bytes.
pub fn verify_guided<'a>(
    s: &'a [u8],
    p: &'a [u8],
    l: &'a [u8],
    guidance: Option<&Guidance>,
) -> (report: Report<'a>)
    ensures
        report.verdict.justified(s@, p@, l@),
{
    let k = match prepare(s, p, l) {
        Ok(k) => k,
        Err(e) => {
            let verdict = if unsupported(e) {
                Verdict::Inconclusive(Pending::Preparation(e))
            } else {
                Verdict::Invalid(e)
            };
            return Report { verdict: try_tiled(s, p, l, verdict), work: Work::empty() };
        },
    };
    let plan = advice::plan_guided(s, p, l, guidance, &k.contract, &k.program);
    let mut guide = Guide::new_guided(plan);
    let verdict = try_tiled(s, p, l, decide(s, p, l, k, &mut guide));
    Report { verdict, work: guide.finish() }
}

} // verus!
