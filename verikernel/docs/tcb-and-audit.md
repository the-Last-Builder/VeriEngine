# Trusted boundary and audit

The audit separates **what is specified** from **how it is proved** and from what remains trusted. A successful proof cannot establish that a specification matches the intended mathematics or that physical hardware matches the model.

## Human-audited declarative sources

| Scope | Review focus |
|---|---|
| [spec_model/src](../spec_model/src/) | Exact rational and dyadic numbers, `OpSpec` data and pure semantics, physical launch declarations. |
| [hardware_numerics/src](../hardware_numerics/src/) | Sealed per-target capability and rounding profiles, finite scalar PTX outcome relations and the conditional finite BF16 dot enclosure. |
| [ptx_semantics/src](../ptx_semantics/src/) | Canonical PTX IR, register and architecture legality, structured lowering, deterministic single-thread operational semantics, finite F32 memory-effect observation, `kernel_satisfies_spec`, PTX 8.7 byte encoding and BF16 warp-fragment semantics. |

These three crates are declarative only: they contain data types, pure `spec fn`s, `proof fn`s and ghost declarations, with no executable `fn` even under `cfg`. Executable verified algorithms live in `certified/src`; file I/O and input parsing live in `cli/src`. The [audit script](../scripts/audit-tcb.sh) computes the current Rust source-line inventory at run time rather than relying on manually maintained totals here.

## Input and serialization boundary

The proofs start from constructible Rust data (`OpSpec`, `CoreLaunch`, `KernelProgram`), not JSON bytes or Rust source text. Only the untrusted CLI decodes text:

- `serde_json` with `float_roundtrip` and `raw_value` decodes the operator manifest and launch JSON. Unknown fields and duplicate fields are rejected.
- [cli/src/dyadic.rs](../cli/src/dyadic.rs) performs directed conversion of binary64 manifest values to `CoreDy`: range minima round toward negative infinity, range maxima toward positive infinity and nonnegative tolerances round down; exact shortest-decimal values are preserved. Keep `float_roundtrip` enabled so decimal parsing does not move a bound or tolerance ([Lesson 60](../../lessons.md#60-json-rounding-of-bounds)).
- `syn` (default features disabled, exactly `full` and `parsing`) parses Rust math source without executing it. The accepted subset is defined in [opspec-semantics.md](opspec-semantics.md); unsupported or ambiguous syntax is rejected with diagnostics.
- The deterministic `verikernel.opspec.frozen.v1` JSON rendering from `FrozenOpSpec` is inspection output only. It is not a wire format consumed by a proof path.

The syntax-to-`OpSpec` conversion and manifest decoding are trusted boundaries if a proof is ever attributed to original Rust source: `syn` does not prove Rust type inference, constant meaning or helper inlining, and the frontend is not Verus-verified. The CLI issues no verdict and cannot authorize assembly or artifacts.

## Mechanical checks

`just audit verikernel` runs the ast-grep rule self-tests and [the TCB audit script](../scripts/audit-tcb.sh). `just check verikernel` additionally runs Verus with Z3 (`-V spinoff-all --no-cheating`) on all four verified crates (`spec_model`, `hardware_numerics`, `ptx_semantics`, `certified`), formatting checks, Clippy with disallowed-type/method denies, and CPU tests for the five core crates and optional tools.

The audit enforces the workspace and dependency layout:

- Five core crates under `verikernel/`: `verikernel-spec-model`, `verikernel-hardware-numerics`, `verikernel-ptx-semantics`, `verikernel-certified`, `verikernel-cli`.
- Optional tools under `tools/`: `verikernel-dsl` (**zero** dependencies, including tests) and `verikernel-sim` (normal dependency only `verikernel-spec-model`; dev-dependencies `verikernel-dsl`, `serde`, `serde_json` with `float_roundtrip`, and `sha2`). Neither tool may depend on a VeriEngine runtime or on `verikernel-certified`; no core crate may depend on either tool.
- Direct core dependencies: `spec_model` uses `vstd`; `hardware_numerics` uses `vstd` and `spec_model`; `ptx_semantics` uses `vstd`, `spec_model` and `hardware_numerics`; `certified` uses `vstd` and the three declarative crates; `cli` uses `spec_model`, `ptx_semantics`, `clap`, `serde`, `serde_json` (`float_roundtrip`, `raw_value`) and `syn` (`full,parsing` with default features disabled).
- No native sources or custom build scripts in the audited crates; every registered Cargo target root declares `#![forbid(unsafe_code)]` and `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]`; no hand-written lint suppressions bypass the disallowed-lint rule.
- The generated `tools/ptx-dsl/PUBLIC_API.rs` matches rustdoc JSON byte-for-byte, with the documented module-depth, top-level item-count, signature-closure and doc-hygiene invariants enforced by [gen_dsl_api.py](../../tools/ptx-dsl/gen_dsl_api.py). Regenerate via `just audit sync-api`; verify via `just audit api`.

The ast-grep rules in [verikernel/rules/](../rules/) reject proof shortcuts and unsafe or unverified code:

| Rule | Rejects |
|---|---|
| `no-assume-admit-truncate` | Assumptions, admissions and directives that bypass proof obligations |
| `no-external-escape` | External items or specifications that bypass verification |
| `no-external-body` | Trusted function bodies |
| `no-unverified-code` | Executable items outside `verus!`, runtime-only replacements and source injection |
| `no-unsafe` | Unsafe Rust and foreign ABI blocks |
| `no-panicking-stubs` | Panicking placeholders and unchecked unwraps outside test code |
| `no-allow-disallowed-lint` | Suppression of the required Clippy restrictions |

## Residual trust

- Verus, Z3 and `vstd` for proof soundness; `rustc` for verified executable code; and the CLI plus `syn`/`serde_json` frontend for passing the intended frozen inputs onward. The frontend conversion is not Verus-verified.
- Hardware numerical profiles are model assumptions, not proofs about `ptxas`, drivers or silicon. Scalar rounding relations require an explicit `.rn` and do not cover contraction or reassociation of unqualified add/sub/mul. The BF16 tensor/fragment models assume finite results within the selected profile's guarded bounds; PTX 8.7 does not specify accumulation order, rounding or subnormal handling for the modeled MMA operation, and the fragments model neither schedules lanes nor models WGMMA.
- `certified` contains verified algorithms and the structural `lower_ptx`/`encode_ptx` functions, but no end-to-end operator-satisfaction theorem or authorization issuer. `encode_ptx` establishes labels, resolved branches, final `ret` and exact PTX 8.7 bytes for an emittable `KernelProgram`; it does not check execution safety or operator correctness.
- `kernel_satisfies_spec` is a separate, narrow deterministic single-thread F32 proposition; exclusion from its subset is not a hardware counterexample, and no CLI or issuer consumes it.
- `tools/ptx-dsl` emits untrusted PTX. `tools/ptx-sim` simulates concrete PTX and runs CPU numerical experiments and calibration checks; its results are diagnostic evidence about examples, not proofs or permission to assemble, attest or deploy.
- No assembly, cubin, attestation or VeriEngine candidate path exists in the current CLI. `ptxas`, the CUDA driver and GPU silicon remain outside the formal model.
