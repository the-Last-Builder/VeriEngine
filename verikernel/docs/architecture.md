# Proof-carrying PTX architecture

VeriKernel separates **finding a witness** from **checking it**. The author, parser and synthesizer can propose any program and evidence. They cannot issue a `CheckedProgram`. Verus and Z3 verify the checker ahead of time; accepting an individual kernel does not require a solver.

## Nine-crate dependency graph

| Tier | Crate | Responsibility |
|---|---|---|
| 0 | `verikernel-spec-model` | Exact rational and dyadic arithmetic, operator definitions, dimension ranges, buffer declarations and launch contracts. |
| 0 | `verikernel-hardware-numerics` | Sealed architecture dispatch, instruction capabilities, resource ceilings and error bounds. |
| 0 | `verikernel-ptx-semantics` | Structured `KernelProgram`, machine predicates, flat control flow, PTX 8.7 byte encoding and theorem statements. |
| 0.5 | `verikernel-spec-io` | Audited JSON schemas, validation, directed numeric conversion and lowering of operator and launch contracts. No proof or simulation logic. |
| 1 | `verikernel-certified` | Sole Verus-verified proof engine: flagship witness checking + canonical PTX emission, general N-D safety VC/certificate checking (`general/`), CFG/loop numerics (`general_num`), and algebraic/specialized functional equivalence (`algebra/`, `func_dag`). |
| 2 | `verikernel-dsl` | Dependency-free Rust builder that exports VKIR or PTX. Neither output is trusted. |
| 2 | `verikernel-synth` | Decodes VKIR and proof JSON, parses and lifts PTX, synthesizes witnesses and compares original and emitted bytes. |
| 2 | `verikernel-sim` | CPU reference evaluator, simulator and tests. Samples help diagnose a discrepancy; they do not certify a kernel. |
| 3 | `verikernel-cli` | Orchestrates `verify` and `compile`, invokes `ptxas`, and handles artifact output and veriengine integration. |

Only Tiers 0 and 1 are Verus-verified. Each Tier 0 crate depends on `vstd` and all earlier Tier 0 crates; `certified` depends on `vstd` and Tier 0, **not** on `spec_io`. The only dependencies of `spec_io` are `spec_model`, `serde` and `serde_json` with `float_roundtrip`.

The [audit](tcb-and-audit.md) enforces the following direct dependencies within VeriKernel:

- `dsl` has no dependencies, including in tests.
- `synth` uses `spec_model`, `ptx_semantics`, `spec_io` and `certified`.
- `cli` uses the same four crates plus `synth`. Its integration tests also use `dsl`.
- `sim` uses Tier 0, `spec_io` and `synth`; its tests also use `certified` and `dsl`. It re-exports `synth::ptx` and the contract types through `sim::spec`. **Nothing depends on `sim`**, so neither compiler path builds the simulator.

## What acceptance means

`--ir` supplies structured VKIR; `--ptx` supplies text to lift into a candidate program. `synth::wire` passes entry declarations to `spec_io` for binding and lowers the instruction tree separately. Both canonical paths submit the decoded specification, launch binding, program and untrusted witness to [the flagship checker](../certified/src/checker.rs). It chooses `hw_profile(launch.target_arch)` internally. Neither the witness nor the author can replace the [Hopper](../hardware_numerics/src/hopper_sm90.rs) or [Blackwell](../hardware_numerics/src/blackwell_sm120.rs) error bounds with more favorable ones.

The postconditions of `check_and_emit_certified_ptx` (`verification_mode = "certified_ir"`) refer to the **same** decoded inputs and program. Read the [formal predicates](../ptx_semantics/src/theorems.rs) for the precise scope:

- **Theorem 1 — certified program contract.** Register references, instruction eligibility and launch resources satisfy the target model. Grid and output extents are positive for valid dimensions. An error envelope meets the output tolerance and any requested finiteness condition; causal attention requires a positive denominator bound. The checker also validates family-specific evidence for synchronization, output partitioning and arithmetic.
- **Theorem 2 — canonical PTX emission.** The emitted bytes equal the complete encoding of a flat module refining the structured program. Labels are unique, branches resolve and the final instruction is `ret`. This is a statement about the emitted PTX, not about machine code produced later.

For external PTX outside the canonical flagship subset (no explicit `--proof` and no `tensor_maps`), the CLI falls back to **`certified_general`** (`ptx_attribution = "lifted_input_ptx"`): `verikernel-synth` lifts the PTX and synthesizes untrusted certificates, which are then independently checked inside Verus-verified `verikernel-certified` across all three domains — general N-D safety (`check_general_program_with_context_and_certs`), CFG/loop numerics (`check_cfg_numerics_cert`), and algebraic/specialized functional equivalence (`check_batch_func_cert`, covering pointwise/gather/scatter/reduce/contract/MMA, TopK sorting networks, paged attention, and chunked WY recurrence). Unlike `certified_ir`, `certified_general` does not pass through the canonical PTX emitter and is conditional on PTX lifting fidelity plus any declared `value_ranges` / `elem_invariants` echoed in the attestation's `verified_contract`.

For external PTX in `certified_ir` mode, a byte mismatch, even in comments or whitespace, prevents attributing the guarantee to the original file. Compile the checked emission, never a separately edited copy.

## Artifacts and provenance

`compile` passes only the emitted PTX to `ptxas`. Request `--out-attestation PATH` to record an **in-toto Statement** with the compiled artifact as its subject. The statement is opt-in provenance, not a witness, a signature or a proof about the CUDA toolchain. Compilation does not require a separate attestation file.
