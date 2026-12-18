# Trusted boundary and audit

This describes the **current** audit. The [target dependency boundaries](../../docs/verikernel.md#target-packages-and-trust-boundary) do not exempt new code from it. Migrate package and path checks with the corresponding sources and negative controls under the [integration rules](../../docs/verikernel-execution.md#integration-and-release).

The audit separates **what is specified** from **how it is proved** and from what remains trusted. A successful proof cannot establish that a specification matches the intended mathematics or that physical hardware matches the model.

## Human-audited declarative sources

| Scope | Review focus |
|---|---|
| [verimath/model](../../verimath/model/src/) | Exact rational and dyadic numbers, [completed reals](../../verimath/model/src/analysis.rs), `OpSpec` data and pure semantics, storage decoding and nearest-even rounding. |
| [launch](../model/src/launch.rs) and [hardware](../model/src/hardware/) | Physical ABI, sealed per-target capability and rounding profiles, finite scalar PTX outcome relations and the conditional finite BF16 dot enclosure. |
| [verikernel/model](../model/src/) | Canonical PTX IR, register and architecture legality, structured lowering, single-thread scalar outcomes and dynamic choices, trace-derived ideal F32 data flow, physical memory-effect observation, `kernel_satisfies_spec`, PTX 8.7 byte encoding and BF16 warp-fragment semantics. |

These two models are declarative only: they contain data types, pure `spec fn`s, `proof fn`s and ghost declarations, with no executable `fn` even under `cfg`. Executable verified algorithms live in `verimath/check`, `verikernel/format` and `verikernel/check`; file I/O and input parsing live in `cli/src`. The [audit script](../scripts/audit-tcb.sh) computes the current Rust source-line inventory at run time rather than relying on manually maintained totals here.

## Input and serialization boundary

The proofs start from constructible Rust data (`OpSpec`, `CoreLaunch`, `KernelProgram`), not JSON bytes or Rust source text. Only the untrusted CLI decodes text:

- `serde_json` with `float_roundtrip` and `raw_value` decodes the operator manifest and launch JSON. Unknown fields and duplicate fields are rejected.
- [cli/src/dyadic.rs](../cli/src/dyadic.rs) performs directed conversion of binary64 manifest values to `CoreDy`: range minima round toward negative infinity, range maxima toward positive infinity and nonnegative tolerances round down; exact shortest-decimal values are preserved. Keep `float_roundtrip` enabled so decimal parsing does not move a bound or tolerance ([Lesson 60](../../lessons.md#60-json-rounding-of-bounds)).
- `syn` (default features disabled, exactly `full` and `parsing`) parses Rust math source without executing it. The accepted subset is defined in [opspec-semantics.md](opspec-semantics.md); unsupported or ambiguous syntax is rejected with diagnostics.
- The deterministic `verikernel.opspec.frozen.v1` JSON rendering from `FrozenOpSpec` is inspection output only. It is not a wire format consumed by a proof path.

The syntax-to-`OpSpec` conversion and manifest decoding are trusted boundaries if a proof is ever attributed to original Rust source: `syn` does not prove Rust type inference, constant meaning or helper inlining, and the frontend is not Verus-verified. The CLI issues no verdict and cannot authorize assembly or artifacts.

## Mechanical checks

`just audit verikernel` runs the ast-grep rule self-tests and [the TCB audit script](../scripts/audit-tcb.sh). `just check verikernel` additionally runs Verus with Z3 (`-V spinoff-all --no-cheating`) on all five verified roots (`verimath-model`, `verimath-check`, `verikernel-model`, `verikernel-format`, `verikernel-check`), formatting checks, Clippy with disallowed-type/method denies, and CPU tests for the five roots, math authoring crates, CLI and optional tools.

The audit enforces the workspace and dependency layout:

- Five verified roots: `verimath-model`, `verimath-check`, `verikernel-model`, `verikernel-format`, `verikernel-check`. Input inspection belongs to the unverified `verikernel-cli`.
- Optional tools under `tools/`: `verikernel-dsl` (**zero** dependencies, including tests) and `verikernel-sim` (normal dependency only `verikernel-model`; dev-dependencies `verikernel-dsl`, `serde`, `serde_json` with `float_roundtrip`, and `sha2`). Neither tool may depend on a VeriEngine runtime or on a checker or `verikernel-format`; no core crate may depend on either tool.
- The unverified `verimath` API and its signature macro are outside the five verified roots. Only `verimath-macros` may declare a procedural macro target; neither author package can depend on a checker, physical model or simulator.
- The ordinary `verikernel` package builds the physical program over math ports. Only the two author layers can use author interfaces. Neither checker depends on an author, nor may the author depend on a checker.
- Direct dependencies are checked for each of the eleven packages, including missing edges. See the [exact dependencies](architecture.md#core-crate-graph). The graph disallows kernel dependencies in VeriMath, checker dependencies in either model or format, and authoring or simulation dependencies in the core.
- The workspace pins `vstd` and `verus_state_machines_macros` to crates.io `=0.0.0-2026-11-01-0251` for the [pinned Verus release](../../image/artifacts.env). Together with `verus_builtin`, `verus_builtin_macros`, `verus_syn` and `verus_prettyplease` they must resolve once each, with the audited source, version, lockfile SHA-256 and feature set. No source overrides, aliases or extra support features. These are Rust dependencies, not a local verifier installation.
- No custom build scripts. The only native source allowed is the standalone `tools/ptx-sim/sota_driver_cublaslt_runner.cu`, built but not run by `check-hw-harness`. Only regular native objects (`.so`, `.a`, `.o`) in the old `verikernel/target/focus/` are exempt from the native artifact check. Links, source and manifests there remain subject to audit.
- Every registered Cargo target root declares `#![forbid(unsafe_code)]` and `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]`; no hand-written lint suppressions bypass the disallowed-lint rule. Author packages must also carry deterministic Clippy policies banning randomized collections and wall-clock access.
- The generated `tools/ptx-dsl/PUBLIC_API.rs` matches rustdoc JSON byte-for-byte, with the documented module-depth, top-level item-count, signature-closure and doc-hygiene invariants enforced by [gen_dsl_api.py](../../tools/ptx-dsl/gen_dsl_api.py). Regenerate via `just audit sync-api`; verify via `just audit api`.

The audit compares physical Rust sources with AST coverage, including hidden files. It applies eleven [local rules](../rules/) and one shared rule:

| Scope | Rules |
|---|---|
| Two declarative models | `spec-purity` rejects executable functions and test code even under `cfg`. |
| Five verified crates | `no-assume-admit-truncate`, `no-external-escape`, `no-external-body` reject proof escapes. `no-unverified-code` restricts items outside `verus!`, macros and public executable preconditions. `verified-attributes` limits attributes, including `verifier::nonlinear` to proof functions. |
| Both private verification suites | `private-proof-suites` rejects every `impl` and any module declaration below file scope, including inside `verus!`. |
| All eleven `src/` trees | `no-panicking-stubs` outside test code and the shared [no-model-or-buffer-literals](../../veriengine/rules/no-model-or-buffer-literals.yml). |
| All eleven `src/` trees and author/CLI/tool integration tests | `no-code-injection`, `no-unsafe`, `no-allow-disallowed-lint`. |

In verified sources, `#[cfg(test)]` is reserved for private inline `mod tests` at file scope and `#[test]` for ordinary Rust tests inside it. Test modules may not contain `verus!` blocks, function modes or nested modules; `spec-purity` excludes tests from specifications. `cfg_attr` is restricted to specific lint contexts.

The only `#[cfg(verus_only)]` declarations are the private `effects_tests` module in `verikernel/check/src/lib.rs` and `opspec_proof_tests` in `verimath/check/src/lib.rs`. The audit requires both `.rs` roots and the seven private links: `effects_tests/copy.rs` and `effects_tests/fma.rs`, their respective `execution.rs` and `math.rs` children, and `effects_tests/copy/vector.rs`. It rejects other suite module declarations and production references to the suite names. Even without such a reference, a verification-only inherent method could override a production trait method, so the `impl` ban covers both roots and their entire subtrees.

Conditional imports, re-exports and enums are forbidden: even an unchanged named import can shadow a module from a glob in just one build. `LoopKind` is an unconditional ghost enum; `effects` and `satisfaction` are unconditional modules. Refer to erased proofs by qualified paths or unconditional module globs. The unused proof-only aliases at the `algebra` root were removed rather than re-exporting executable helpers; `algebra::math` remains public and `poly` stays private. These are syntactic checks, not a proof of equivalent macro expansion, name resolution or compiler behavior across builds.

The audit reads Just's parsed JSON to check the root `audit`/`check` routes, local gate dependencies, rule and audit commands, and all five offline, locked Verus commands with `--fwd-verus-args-to roots` and `-V spinoff-all --no-cheating`. It pins the fail-fast script and a fresh target shared only within that gate, in dependency order. A previous build with different forwarded arguments is not evidence that the required checks ran. The audit does not pin the bodies of the formatting or Cargo test recipes. [Negative controls](../rule-tests/audit-negative.sh) mutate private copies to exercise recipe changes, hidden sources, manifest and dependency violations, missing target attributes and conditional bindings.

## Residual trust

- Verus, Z3 and `vstd` for proof soundness; Cargo, its local cache, the pinned support macros and `rustc` for verified executable code; and the CLI plus `syn`/`serde_json` frontend for passing the intended frozen inputs onward. The frontend conversion is not Verus-verified. The [ordinary Rust consumer](development.md#ordinary-rust-consumers) exercises the same executable definitions after ghost erasure, not a second proof or a proof of compiler correspondence.
- Hardware numerical profiles are model assumptions, not proofs about `ptxas`, drivers or silicon. The [Blackwell calibration data](../../tools/ptx-sim/calibration/sm120_error_bounds_calibration.json) are diagnostic evidence only. Scalar rounding relations require an explicit `.rn` and do not cover contraction or reassociation of unqualified add/sub/mul. The BF16 tensor/fragment models assume finite results within the selected profile's guarded bounds; PTX 8.7 does not specify accumulation order, rounding or subnormal handling for the modeled MMA operation.
- [warp::mma_step](../model/src/warp.rs) is conditional on the actual program, launch target and 32 live, converged participants in physical lane order. A common PC does not prove participation. Account for every `Next`; `Unsupported` cannot advance. This single collective supplies neither scheduling nor a kernel satisfaction proof.
- Satisfaction binds `add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `fma.rn.f32` and `max.f32` to the launch target and quantifies over every choice stream. Separate multiply and add consume separate choices and round independently; there are no implicit-rounding add/sub/mul variants. Review [physical steps](../model/src/operational/scalar.rs), [ideal data flow](../model/src/ideal.rs) and [return obligations](../model/src/satisfaction.rs) together. The ideal fold must not replace the physical numerical policy or select different operands, addresses or control flow. A trace control with initialized registers is not a whole-kernel proof.
- `verikernel-format` contains the structural `lower_ptx`/`encode_ptx` functions. `encode_ptx` establishes labels, resolved branches, final `ret` and exact PTX 8.7 bytes for an emittable `KernelProgram`; it does not check execution safety or operator correctness.
- Review [printed labels](../model/src/encoding.rs) separately from [counted-loop progress](../model/src/counted_loop.rs). A unique branch target does not imply termination. Check the positive step, non-wrapping final index and body progress on the actual trace; a DSL loop candidate establishes none of these.
- [bind_ptx](../check/src/access.rs) compares complete canonical bytes once and retains only the private module used for encoding. `BoundPtx::find_access` proves match existence and witness validity relative to every program related by `rep`, not by assuming that an arbitrary module is valid. Optional typed candidates need not be correct; they cannot change match existence for a fixed query. There is no verified PTX or hints parser. Review the [scalar steps](../model/src/address.rs) for wrapped addresses and explicit faults. Neither byte identity nor a successful step establishes memory permission.
- [Grid replay and completion](architecture.md#conditional-grid-results) do not establish hardware visibility or progress. Check isolated returns and conflict freedom independently of attempted-load visibility, and require service progress for eventual termination. A permitted per-thread vector trace does not prove global store coverage.
- The private singleton F32 [direct and indexed copy](../check/src/effects_tests/copy.rs) and [shift](../check/src/effects_tests/fma.rs) proofs establish `kernel_satisfies_spec` and construct instances on SM90a and SM120a. The index-one variant still matches both sites but can return after writing outside both buffers. Two returning shift counterexamples separate the obligations: a zero FMA addend violates only the ideal formula, while a tighter budget at input one fails only the physical error bound. None of these theorems covers source parsing or physical hardware or provides a general checker, executable verdict or artifact publication path.
- `tools/ptx-dsl` emits untrusted PTX. `tools/ptx-sim` simulates concrete PTX and runs CPU numerical experiments and calibration checks; its results are diagnostic evidence about examples, not proofs or permission to assemble, attest or deploy.
- No assembly, cubin, attestation or VeriEngine candidate path exists in the current CLI. `ptxas`, the CUDA driver and GPU silicon remain outside the formal model.
