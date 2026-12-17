//! Structural correspondence only. The bytes need not implement any operator or be safe to run.
use crate::encoding::*;
use crate::ir::*;
use crate::machine::*;
use verikernel_spec_model::*;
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

/// Structural lowering implies label uniqueness and branch scoping for the encoded module.
pub proof fn lemma_ptx_refines_program(
    launch: CoreLaunch,
    prog: KernelProgram,
    ast: VerifiedPtxModule,
    ptx_bytes: Seq<u8>,
)
    requires
        spec_ast_refines_program(launch, prog, ast),
        ptx_bytes =~= spec_encode_ptx_module(launch, ast),
    ensures
        spec_ptx_refines_program(launch, prog, ptx_bytes),
{
    lemma_ast_refines_labels_unique_and_scoped(launch, prog, ast);
}

} // verus!
