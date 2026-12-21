//! Top-level declarative kernel certification, violation, and byte-refinement specifications.
//!
//! Structural correspondence fixes the launch, program and proposed bytes first. One and the same
//! flat module must witness all clauses: a well-scoped lowering and a different module that happens
//! to print the bytes would not suffice. `=~=` compares sequences by length and element, so even
//! omitting the final newline fails the byte comparison.
//!
//! `certified` and `violated` state the pure model-level kernel truth obligations independently of
//! any wire encoding or executable verifier. Byte-level wire verification wraps these predicates
//! with canonical frame decoding in `verikernel-check`.
use crate::encoding::*;
use crate::ir::*;
use crate::launch::*;
use crate::machine::*;
use crate::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// For `CoreLaunch` `launch`, structured `KernelProgram` `prog`, and byte sequence `ptx_bytes`:
/// 1. There exists a flat PTX module `ast` satisfying `spec_ast_refines_program(launch, prog, ast)`
///    (exact structured-to-flat control-flow lowering, metadata and next-label accounting);
/// 2. Every label in `ast.lines@` is unique, every branch resolves to a label in `ast.lines@`,
///    and `ast.lines@` is non-empty and ends with `FlatPtxLine::Ret`;
/// 3. `ptx_bytes` equals the **exact full byte sequence** `spec_encode_ptx_module(launch, ast)`
///    defined by the PTX 8.7 canonical syntax encoder in `encoding.rs`.
pub open spec fn spec_ptx_refines_program(
    launch: CoreLaunch,
    prog: KernelProgram,
    ptx_bytes: Seq<u8>,
) -> bool {
    exists|ast: VerifiedPtxModule|
        {
            &&& spec_ast_refines_program(launch, prog, ast)
            &&& spec_labels_unique(ast.lines@)
            &&& spec_branches_well_scoped(ast.lines@)
            &&& ast.lines@.len() > 0 && ast.lines@.last() == FlatPtxLine::Ret
            &&& ptx_bytes =~= spec_encode_ptx_module(launch, ast)
        }
}

/// Pure declarative certification predicate: `program` satisfies `spec` under `launch`,
/// and `ptx_bytes` refines `program` under `launch`.
pub open spec fn certified(
    spec: &OpSpec,
    program: &KernelProgram,
    launch: &CoreLaunch,
    ptx_bytes: Seq<u8>,
) -> bool {
    &&& kernel_satisfies_spec(spec, program, launch)
    &&& spec_ptx_refines_program(*launch, *program, ptx_bytes)
}

/// Pure declarative refutation predicate: `program` does not satisfy `spec` under `launch`.
pub open spec fn violated(spec: &OpSpec, program: &KernelProgram, launch: &CoreLaunch) -> bool {
    !kernel_satisfies_spec(spec, program, launch)
}

} // verus!
