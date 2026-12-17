//! Top-level Target Theorems (Theorem 1 & Theorem 2) of VeriKernel.
//!
//! The mathematical definitions referenced by these theorem statements live in the three minimal
//! Tier-0 crates:
//!   1. `verikernel/spec_model/` — exact numbers and operator mathematics
//!   2. `verikernel/hardware_numerics/` — per-GPU numerical and capability profiles
//!   3. `verikernel/ptx_semantics/` — minimal PTX-IR, register/arch legality, proved label-unique
//!      structured-to-flat lowering, full-byte PTX 8.7 canonical encoder, and this file
//!
//! What a `PASS` from `verikernel-certified` guarantees also depends on the checker and emitter
//! postconditions in `verikernel/certified/` and on the trusted base documented in
//! `verikernel/docs/tcb-and-audit.md`. These predicates cover the modeled contract, emission
//! structure and canonical bytes; they are not a general execution-satisfaction theorem for
//! arbitrary PTX or `OpSpec`.
//!
//! All four Verus crates (`spec_model`, `hardware_numerics`, `ptx_semantics`, and `certified`)
//! verify under `cargo verus verify --no-cheating` with zero `axiom fn`, zero `uninterp`,
//! zero `assume`, zero `admit`, zero `external_body`, and zero `unsafe`.
use crate::encoding::*;
use crate::ir::*;
use crate::machine::*;
use verikernel_hardware_numerics::*;
use verikernel_spec_model::*;
use vstd::prelude::*;

verus! {

/// **Theorem 1 — Certified Program Contract**:
///
/// For `CoreOpSpec` `spec`, `CoreLaunch` `launch`, and `KernelProgram` `prog`, with
/// `hw = spec_hw_profile(launch.target_arch)`:
/// 1. `spec_program_regs_and_arch_valid(&prog, &launch, hw)` holds: instruction operands and
///    structured control-flow registers checked by `spec_body_regs_and_arch_ok` are within the
///    program's declared register counts, architecture-specific instructions are allowed by
///    `hw.caps`, and the modeled launch SMEM/thread/per-thread-register bounds hold;
/// 2. `spec_output_domain_valid(spec, launch)` holds: every valid dimension valuation gives a
///    positive launch grid and positive extents for declared output buffers;
/// 3. There exists a well-formed `CoreErrorEnvelope` `env` satisfying
///    `spec_output_envelope_ok(spec, hw, env)` (the declared output tolerance when present for
///    every value enclosed by `env`, plus finiteness when `spec.require_finite`), and for
///    `CausalGqaAttention` a positive attention denominator lower bound
///    `spec_attn_denom_lb_valid(hw, l_min)`.
///
/// (`verikernel-certified::check_certified_kernel` also establishes `spec_certified_kernel_sound`
/// on the returned `CheckedProgram`, covering its validity predicates and family-specific
/// synchronization, partition and arithmetic certificates.)
pub open spec fn spec_theorem1_certified_program_contract(
    spec: CoreOpSpec,
    launch: CoreLaunch,
    prog: KernelProgram,
) -> bool {
    let hw = spec_hw_profile(launch.target_arch);
    &&& spec_program_regs_and_arch_valid(&prog, &launch, hw)
    &&& spec_output_domain_valid(spec, launch)
    &&& exists|env: CoreErrorEnvelope|
        {
            &&& spec_output_envelope_ok(spec, hw, env)
            &&& (spec.op is CausalGqaAttention ==> exists|l_min: CoreDy|
                spec_attn_denom_lb_valid(hw, l_min))
        }
}

/// **Theorem 2 — Structural Refinement and Canonical Full-Byte PTX Emission**:
///
/// For `CoreLaunch` `launch`, structured `KernelProgram` `prog`, and byte sequence `ptx_bytes`:
/// 1. There exists a flat PTX module `ast` satisfying `spec_ast_refines_program(launch, prog, ast)`
///    (exact structured-to-flat control-flow lowering, metadata and next-label accounting);
/// 2. Every label in `ast.lines@` is unique, every branch resolves to a label in `ast.lines@`,
///    and `ast.lines@` is non-empty and ends with `FlatPtxLine::Ret`;
/// 3. `ptx_bytes` equals the **exact full byte sequence** `spec_encode_ptx_module(launch, ast)`
///    defined by the PTX 8.7 canonical syntax encoder in `encoding.rs`.
pub open spec fn spec_theorem2_ptx_refines_program(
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

/// Helper lemma: whenever `ast` satisfies `spec_ast_refines_program` and `ptx_bytes` matches
/// `spec_encode_ptx_module`, Theorem 2 holds automatically via the proved label-uniqueness &
/// branch-scoping theorem in `machine.rs`.
pub proof fn lemma_establish_theorem2(
    launch: CoreLaunch,
    prog: KernelProgram,
    ast: VerifiedPtxModule,
    ptx_bytes: Seq<u8>,
)
    requires
        spec_ast_refines_program(launch, prog, ast),
        ptx_bytes =~= spec_encode_ptx_module(launch, ast),
    ensures
        spec_theorem2_ptx_refines_program(launch, prog, ptx_bytes),
{
    lemma_ast_refines_labels_unique_and_scoped(launch, prog, ast);
}

} // verus!
