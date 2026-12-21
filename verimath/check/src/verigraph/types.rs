//! Public diagnostic, verdict, certificate, and extracted-cut types for `VeriGraph`.
use verimath_model::graph::*;
use verimath_model::number::{CoreErrorEnvelope, CoreValueRange};
use verimath_model::opspec::{OpSpec, Storage, TolerancePolicy, ValueId};
use vstd::prelude::*;

verus! {

/// Structural defect in an `OpSpec` or `GraphSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureError {
    Capacity,
    InvalidDimBound,
    InvalidScalarDecl,
    InvalidBufferDecl,
    InvalidConstraint,
    InvalidEffects,
    InvalidMathGraph,
    InvalidOutputTyping,
    InvalidNumerics,
    InvalidSlotDecl,
    DuplicateExternalSlot,
    MissingExternalSlot,
    DuplicateStateTransition,
    MissingStateTransition,
    CallBindingLength,
    CallDimOutOfRange,
    CallDimNarrowed,
    CallScalarOutOfRange,
    CallScalarIncompatible,
    CallSlotOutOfRange,
    CallSlotTypeMismatch,
    CallSlotShapeMismatch,
    CallModeIncompatible,
}

/// Exact structural dependency difference identified on a semantic mismatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DependencyDiff {
    /// Reference reads external/state buffer `expected_buf`, candidate reads `actual_buf`.
    WrongBufferRead { expected_buf: u32, actual_buf: u32 },
    /// Reference reads scalar `expected_scalar`, candidate reads `actual_scalar`.
    WrongScalarRead { expected_scalar: u32, actual_scalar: u32 },
    /// Reference depends on coordinate axis `expected_axis`, candidate depends on `actual_axis`.
    WrongCoordAxis { expected_axis: u32, actual_axis: u32 },
    /// General structural expression difference.
    ExprMismatch,
}

/// Specific reason verification stopped with `Inconclusive`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedReason {
    SymbolicDims,
    NonConstExtent,
    UnsupportedStorage,
    UnsupportedExpr,
    ExactBitsAfterApproximation,
    DomainNonEmptinessUnproved,
    UnboundedInputRange,
    ArithmeticOverflow,
}

/// Summary of the verified graph decomposition attached to `GraphVerdict::Pass`.
#[derive(Debug, PartialEq, Eq)]
pub struct GraphCertificate {
    pub call_count: usize,
    pub slot_count: usize,
    pub verified_outputs: Vec<u32>,
    pub verified_states: Vec<u32>,
    pub output_envelopes: Vec<(u32, CoreErrorEnvelope)>,
}

/// Checked violation refuting `graph_satisfied(ref_spec, graph)`.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphViolation {
    /// The reference specification itself is structurally malformed.
    MalformedReference { code: StructureError },
    /// The candidate graph violates structural or interface well-formedness.
    MalformedGraph { opt_call: Option<usize>, opt_slot: Option<u32>, code: StructureError },
    /// A persistent state transition declares a mismatched read or write slot.
    WrongStateSlot { ref_state_buf: u32, expected_slot: u32, actual_slot: u32 },
    /// An external output or persistent state slot was never written.
    UnwrittenOutput { ref_buf: u32, slot: u32 },
    /// An external output or persistent state slot was written by more than one call.
    DuplicateOutputWrite { ref_buf: u32, slot: u32, first_call: usize, second_call: usize },
    /// A call reads an intermediate or output slot before any call writes it.
    UninitializedRead { call: usize, local_buf: u32, slot: u32 },
    /// A call writes to a read-only external input slot or aliases two writable outputs.
    IllegalWrite { call: usize, local_buf: u32, slot: u32 },
    /// A call writes to a protected null-slot state without preserving `null_slot_protected`.
    ProtectedSlotViolation { call: usize, local_buf: u32, slot: u32 },
    /// A call's minimum accumulator precision is weaker than the reference requirement.
    InsufficientAccDtype { call: usize, actual: Storage, required: Storage },
    /// Checked semantic mismatch backed by a verified concrete counterexample witness.
    SemanticMismatch {
        ref_buf: u32,
        is_state: bool,
        diff: DependencyDiff,
        witness_coord: Vec<u64>,
        ref_interval: CoreValueRange,
        cand_interval: CoreValueRange,
    },
}

/// Reason `verify_graph_decomposition` could not prove `Pass` or refute with `Fail`.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphInconclusive {
    /// Conservative propagated error envelope exceeded the output's tolerance budget.
    ErrorBudgetExceeded {
        ref_buf: u32,
        required_policy: TolerancePolicy,
        propagated: CoreErrorEnvelope,
    },
    /// Conservative intermediate range exceeded a downstream call's declared `value_range`.
    IntermediateRangeExceeded {
        call: usize,
        local_buf: u32,
        slot: u32,
        propagated: CoreErrorEnvelope,
    },
    /// Ideal equivalence could not be proven structurally and no concrete witness separated them.
    EquivalenceUnproved { ref_buf: u32, is_state: bool, diff: DependencyDiff },
    /// The reference or candidate uses a feature outside the checker's supported subset.
    Unsupported { reason: UnsupportedReason },
}

/// Three-valued verdict of `verify_graph_decomposition`.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, PartialEq, Eq)]
pub enum GraphVerdict {
    Pass(GraphCertificate),
    Fail(GraphViolation),
    Inconclusive(GraphInconclusive),
}

/// Standalone extracted cut `OpSpec` with exact live-in and live-out boundaries.
#[derive(Debug)]
pub struct ExtractedCut {
    pub spec: OpSpec,
    /// Reference `ValueId`s corresponding to the cut's `In` buffers (after any external buffers).
    pub live_ins: Vec<ValueId>,
    /// Reference `ValueId`s required as live-outs of this cut region, in deterministic ascending order.
    pub live_outs: Vec<ValueId>,
    /// Corresponding external reference buffer IDs carried into the cut as `In` buffers.
    pub external_in_bufs: Vec<u32>,
    /// Corresponding external reference output/state buffer IDs produced by this cut, if any.
    pub external_out_bufs: Vec<Option<u32>>,
}

/// Rejection reason for `extract_cut_spec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutExtractError {
    MalformedReference(StructureError),
    InvalidCutNode { node: u32 },
    InvalidCutInput { node: u32 },
    DuplicateCutInput { node: u32 },
    CutInputInsideRegion { node: u32 },
    MissingLiveOutSpec { node: u32 },
    MissingCutInputForExternalNode { node: u32 },
    EmptyCutOutputs,
    InvalidCutPolicy,
    Capacity,
}

} // verus!
