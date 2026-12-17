# Trusted computing base and audit

The Minimal-TCB design separates human review of **what is specified** from machine verification of **how the checker establishes it**. A successful proof cannot establish that a specification matches the intended mathematics or a physical GPU.

## Human-audited source inventory

The [audit script](../scripts/audit-tcb.sh) counts every physical line in each Rust source tree, including comments, tests and blank lines. The serialization boundary is reported separately, not added to Tier 0.

| Scope | Lines | Review for |
|---|---:|---|
| [spec_model/src](../spec_model/src/) | 2,964 | Declarative exact arithmetic, generic expression semantics, domain/numeric/effect obligations and launch definitions |
| [hardware_numerics/src](../hardware_numerics/src/) | 364 | Declarative per-target capabilities and rounding, subnormal and approximation bounds |
| [ptx_semantics/src](../ptx_semantics/src/) | 7,242 | IR, machine predicates, lowering, concrete single-thread operational semantics, finite F32 effects observation, PTX encoding and theorem statements |
| **Tier 0 total** | **10,570** | |
| [spec_io/src](../spec_io/src/) (Tier 0.5) | 4,989 | Operator and launch JSON, symbolic validation, numeric conversion, declaration binding and lowering |

Tier 0 is declarative only: it contains no executable functions or methods. Executable `CoreDy` constructors, target capability helpers and `hw_profile` construction live in `certified` (`numerics/dyadic.rs` and `profile.rs`), each with a Verus refinement proof against the independent `spec_model` and target-specific `hardware_numerics` specifications. Constructible `OpSpec` witnesses and rejected counterexamples are verified in `certified/src/opspec_proof_tests.rs` rather than a specification crate. The concrete single-thread operational semantics and conditional F32 effects observation in `ptx_semantics` are pure specification and proof definitions for a narrow subset; they do not alter `certified` acceptance or establish a general kernel-satisfaction theorem.

## Serialization is an explicit boundary

The proofs start at `CoreOpSpec`, `CoreLaunch` and `KernelProgram`, not arbitrary JSON bytes. Review the [schemas](../spec_io/src/lib.rs), [validation](../spec_io/src/validate.rs), [conversion helpers](../spec_io/src/dyadic.rs) and [lowering](../spec_io/src/lower.rs) when changing how a caller's contract is interpreted. `spec_io` depends only on `spec_model`, `serde` and `serde_json`. It neither parses programs nor checks witnesses.

[The untrusted program adapter](../synth/src/wire.rs) decodes VKIR and proof JSON. It passes the ordered entry declarations to `spec_io` and maps the program body to the core IR. A witness is checked even when read from disk. Neither the synthesizer nor the CLI depends on the simulator.

[Lesson 60](../../lessons.md#60-json-rounding-of-bounds): parsing a decimal one binary64 unit away can silently move a tolerance. Keep `serde_json`'s `float_roundtrip` enabled. When converting to dyadics, round input minima down and maxima up, but round nonnegative absolute and relative tolerances **down**. Preserve exactly representable values. This avoids narrowing the input domain or granting a larger budget. The conversion uses the parsed value's shortest round-trip decimal, not the original spelling. Report upper error bounds outward.

## Mechanical checks

`just check verikernel` runs Verus with Z3, `-V spinoff-all` and `--no-cheating` on all three Tier 0 crates and `certified`. The [Justfile](../Justfile) also runs rule tests and the audit; `just audit verikernel` runs just those checks.

The seven [ast-grep rules](../rules/) use `tree-sitter-verus`. All seven apply to the four verified source trees. The last three apply to the other five source trees as well.

| Rule | Rejects |
|---|---|
| `no-assume-admit-truncate` | Assumptions, admissions and directives that bypass proof obligations |
| `no-external-escape` | External items or specifications that bypass verification |
| `no-external-body` | Trusted function bodies |
| `no-unverified-code` | Executable items outside `verus!`, runtime-only replacements and source injection |
| `no-unsafe` | Unsafe Rust and foreign ABI blocks |
| `no-panicking-stubs` | Panicking placeholders and unchecked unwraps outside test code |
| `no-allow-disallowed-lint` | Suppression of the required Clippy restrictions |

`audit-tcb.sh` enforces the [nine-crate graph](architecture.md#nine-crate-dependency-graph) using Cargo metadata and resolved dependency trees, including target-specific, optional and test edges. It checks `float_roundtrip` on the boundary itself, permits `syn` only as a CLI normal dependency with default features disabled and exactly `full,parsing` resolved, rejects any workspace dependency on `verikernel-sim` and checks that the CLI and synthesizer cannot reach it transitively. It rejects native sources and build scripts inside the crates, checks the mandatory safety and Clippy attributes on Cargo target roots, and checks the dependency-free DSL's generated API against rustdoc.

## Residual trust

Review the input contract, the serialization boundary and the modeled hardware assumptions. We rely on Verus/Z3 and `vstd` for proof soundness, `rustc` for the executable checker, and the CLI for passing the right bytes and launch data onward. In `certified_general` mode (`ptx_attribution = "lifted_input_ptx"`), acceptance is additionally conditional on `verikernel-synth`'s PTX-to-IR lifting fidelity and any caller-declared `elem_invariants` / `value_ranges` echoed in `verified_contract`. We also rely on `ptxas`, the CUDA driver and GPU silicon to preserve the modeled PTX behavior. Neither the byte theorem nor a successful silicon benchmark proves that last link.
