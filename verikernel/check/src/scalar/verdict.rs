//! Executable decision boundary. Only the verified pass path can construct
//! a bound kernel. Decoding, lowering and replay alone do not authorize it.
use super::compare::Mismatch;
use super::guidance::{Guide, Work};
use super::truth::*;
use super::{
    coverage, disagreement, outputs, prepare, replay, spacing, LowerError, PrepareError, Prepared,
};
use crate::advice;
use crate::operands::{OperandError, OperandIssue};
use verikernel_format::hint::Hints;
use verikernel_format::{emit::EmitError, launch::*, operator::*, program::*, WireError};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::*;
use verikernel_model::theorems::*;
use verimath_check::graph::{domain::*, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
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
        | PrepareError::UnsupportedDomain => true,
        PrepareError::Lower(
            issue,
        ) => matches!(issue,
            LowerError::UnsupportedDimensions | LowerError::UnsupportedScalars
            | LowerError::UnsupportedBlock { .. } | LowerError::UnsupportedGrid { .. }
            | LowerError::UnsupportedSharedMemory | LowerError::UnsupportedTensorMaps
            | LowerError::UnsupportedStorage { .. } | LowerError::UnsupportedRank { .. }
            | LowerError::UnsupportedControlFlow { .. } | LowerError::UnsupportedOpcode { .. }
            | LowerError::Emit(EmitError::NestingLimit | EmitError::LabelSpaceExhausted)
            | LowerError::Operand(OperandError { code: OperandIssue::UnsupportedArchFeature | OperandIssue::UnsupportedInstructionPattern, .. })),
        _ => false,
    }
}

// Confirm a concrete violation only after validating *all* reference outputs,
// including those beyond the first mismatch. The comparison itself is no witness.
fn counterexample(guide: &mut Guide, k: &Prepared, r: &replay::Run, issue: outputs::Issue) -> (w:
    Option<Violation>)
    requires
        old(guide).sound(&k.contract),
        indexed(&k.contract, k.outputs@),
        static_f32(&k.contract),
        numerics_well_formed(&k.contract),
        f32_launch_valid(&k.contract, &k.launch),
        kernel_program_valid(&k.program, &k.launch),
        r.returned(&k.contract, &k.program, &k.launch, single_thread_coords()),
        coverage::covered(&k.contract, r.writes@),
    ensures
        w is Some ==> w->Some_0.refutes(&k.contract, &k.program, &k.launch),
{
    let outputs::Issue::Mismatch { cell, mismatch } = issue else {
        return None;
    };
    if !matches!(mismatch, Mismatch::IdealMismatch | Mismatch::InsufficientBound) {
        return None;
    }
    let s = &k.contract;
    let b = cell.buffer as usize;
    if b >= k.outputs.len() || !coverage::in_vector(s, cell) {
        return None;
    }
    let Some(output) = k.outputs[b] else {
        return None;
    };
    if !outputs::valid(guide, s, &k.outputs, k.max_cells) {
        return None;
    }
    if disagreement::differs(guide, s, output, cell, &r.writes, &r.values) {
        proof {
            lemma_disagreement(s, &k.program, &k.launch, r, output as int, cell);
        }
        return Some(Violation::IdealAtZero { output, cell, steps: r.steps });
    }
    if spacing::excludes(guide, s, output, cell) {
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

fn decide<'a>(s: &'a [u8], p: &'a [u8], l: &'a [u8], k: Prepared, guide: &mut Guide) -> (result:
    Verdict<'a>)
    requires
        k.bound(s@, p@, l@),
        old(guide).sound(&k.contract),
    ensures
        result.justified(s@, p@, l@),
{
    let Some(coords) = replay::coordinates(&k.launch, 0) else {
        return Verdict::Inconclusive(
            Pending::Preparation(PrepareError::Lower(LowerError::UnsupportedGrid { axis: 0 })),
        );
    };
    assert(coords == single_thread_coords());
    let r = match replay::replay(guide, &k, coords) {
        Ok(r) => r,
        Err(e) => return Verdict::Inconclusive(Pending::Execution(e)),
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
    if let Err(issue) = outputs::check(guide, &k.contract, &k.outputs, &r.writes, &r.values) {
        if let Some(w) = counterexample(guide, &k, &r, issue) {
            assert(violated(s@, p@, l@, w));
            return Verdict::Fail(w);
        }
        return Verdict::Inconclusive(Pending::Output(issue));
    }
    proof {
        lemma_satisfied(&k.contract, &k.program, &k.launch, &r);
        assert(certified(s@, p@, l@, k.ptx@));
    }
    Verdict::Pass(CheckedKernel { s, p, l, ptx: k.ptx })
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
            return Report { verdict, work: Work::empty() };
        },
    };
    let plan = advice::plan(s, p, l, hints, &k.contract, &k.program);
    let mut guide = Guide::new(plan);
    let verdict = decide(s, p, l, k, &mut guide);
    Report { verdict, work: guide.finish() }
}

} // verus!
