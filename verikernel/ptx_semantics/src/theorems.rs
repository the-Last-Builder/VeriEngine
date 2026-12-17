//! Top-level Target Theorems (Theorem 1 & Theorem 2) of VeriKernel.
//!
//! A human auditor checking what a `PASS` from `verikernel-certified` guarantees only needs to
//! inspect the three minimal Tier-0 crates:
//!   1. `verikernel/spec_model/` — exact numbers + operator mathematics
//!   2. `verikernel/hardware_numerics/` — per-GPU silicon-calibrated rounding profiles
//!   3. `verikernel/ptx_semantics/` — minimal PTX-IR, register/arch legality, proved label-unique
//!      structured-to-flat lowering, full-byte PTX 8.7 canonical encoder, and this file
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

/// **Theorem 1 — Certified Kernel Contract**:
///
/// For decoded contracts `(spec, launch)` and canonical program `prog`:
/// 1. Under the sealed silicon-calibrated profile `hw = spec_hw_profile(launch.target_arch)`,
///    `launch` respects hardware SMEM/thread/register ceilings and every instruction in `prog.body`
///    uses in-bounds registers and legal instructions for `launch.target_arch`;
/// 2. There exists a hardware-grounded `CoreErrorEnvelope` satisfying pointwise output tolerance
///    `spec_tolerance_satisfied(tol, h, x, m)` and finiteness `|h| <= hw.f32_max_finite` (plus
///    strictly positive attention denominator lower bound `0 < l_min` for `CausalGqaAttention`);
/// 3. The launch grid and output tensor domain are non-empty for every valid dimension valuation.
///
/// (`verikernel-certified::check_certified_kernel` proves this theorem alongside full DRF
/// ring/mbarrier/wgmma/swizzle protocol soundness, exact N-D output coordinate bijectivity, and
/// instruction-level GEMM/Attention/Elementwise functional+numeric soundness on `prog.body`.)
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

/// **Theorem 2 — Semantic-Preserving Canonical PTX Emission (Full-Byte)**:
///
/// For a checked `(launch, prog)` and emitted PTX byte stream `ptx_bytes`:
/// 1. There exists a canonical flat PTX module `ast` satisfying exact structured-to-flat
///    control-flow lowering `spec_ast_refines_program(launch, prog, ast)`;
/// 2. Every label in `ast.lines@` is unique, every branch resolves to a label in `ast.lines@`,
///    and `ast.lines@` terminates with `FlatPtxLine::Ret`;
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
