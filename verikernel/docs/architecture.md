# VeriKernel architecture

VeriKernel separates human-reviewed declarative specifications from Verus-verified algorithms and untrusted input tools. There is no acceptance checker, verdict issuer or assembly path in the core API: `verikernel-certified` exposes verified components and a structural PTX encoder, and `verikernel-cli` only inspects frozen inputs.

## Core crate graph

| Crate | Responsibility |
|---|---|
| `verikernel-spec-model` | Exact integer-polynomial rationals and dyadics, generic `OpSpec` data with independent `well_formed`, domain, definedness, effect and numeric semantics, and physical launch declarations (`CoreLaunch`, `CoreParamKind`, `DimExpr`, tensor-map and shared-memory declarations). |
| `verikernel-hardware-numerics` | Sealed per-target capability and rounding profiles selected by `TargetArch`, conditional scalar PTX outcome relations on finite operands, and the conditional finite BF16 dot enclosure. |
| `verikernel-ptx-semantics` | Canonical virtual-register IR, target/register legality and structured-to-flat lowering, deterministic single-thread operational semantics, finite F32 memory-effect observation, the narrow `kernel_satisfies_spec` proposition, PTX 8.7 byte encoding, the structural-correspondence predicate, and BF16 warp-fragment register semantics. |
| `verikernel-certified` | Verus-verified numerical, algebraic, partition/swizzle/span, operand-validation, hardware-profile and conditional attention-denominator components, plus `lower_ptx` and `encode_ptx`. |
| `verikernel-cli` | Thin, untrusted input parsing and I/O: Rust math + manifest freezing, launch binding, straight-line PTX parsing and `INSPECT ONLY · not verified` output. |

The three specification crates (`spec_model`, `hardware_numerics`, `ptx_semantics`) are strictly declarative: data types, pure `spec fn`s and `proof fn`s only, with no executable `fn` even under `cfg`. `certified` contains the verified executable algorithms and structural encoder. `cli` owns file reading, `serde_json`/`syn` input parsing and stdout/stderr output.

Direct dependencies are:

- `spec_model` uses `vstd` only.
- `hardware_numerics` uses `vstd` and `spec_model`.
- `ptx_semantics` uses `vstd`, `spec_model` and `hardware_numerics`.
- `certified` uses `vstd` and the three declarative crates.
- `cli` uses `spec_model`, `ptx_semantics`, `clap`, `serde`, `serde_json` (with `float_roundtrip` and `raw_value`) and `syn` (default features disabled, `full,parsing`). It does not depend on `certified`, on either optional tool, or on VeriEngine.
- `tools/ptx-dsl` has no dependencies, including in tests.
- `tools/ptx-sim` depends normally only on `spec_model`; its dev-dependencies are `verikernel-dsl`, `serde`, `serde_json` (with `float_roundtrip`) and `sha2`. It has no runtime or verifier dependency, and no core crate depends on it.

## Structural lowering and canonical encoding

[certified/src/emit.rs](../certified/src/emit.rs) exports two executable functions with no caller preconditions:

- `lower_ptx(&CoreLaunch, &KernelProgram) -> Result<VerifiedPtxModule, EmitError>`
- `encode_ptx(&CoreLaunch, &KernelProgram) -> Result<Vec<u8>, EmitError>`

They succeed exactly when `spec_program_emittable` holds: valid PTX symbols and launch declarations, label space below `u32::MAX`, and structured control flow within `MAX_STMT_DEPTH` (64 nested branches or loops). `lower_ptx` proves `spec_ast_refines_program` (exact structured-to-flat lowering, metadata and label accounting), unique labels, resolved branch targets, and a non-empty line sequence ending in `ret`. `encode_ptx` returns the exact PTX 8.7 bytes of `spec_encode_ptx_module` and proves the `spec_ptx_refines_program` correspondence. Rejection is structural and does not assert anything about execution safety or operator correctness. Successful encoding is not authorization to assemble or deploy.

`CoreLaunch` is the sole entry-name and target authority for both lowering and encoding; `KernelProgram` carries register counts and the structured body only.

## Single-thread satisfaction subset

[ptx_semantics/src/satisfaction.rs](../ptx_semantics/src/satisfaction.rs) defines `kernel_satisfies_spec(s, p, l)` independently of the CLI and of `encode_ptx`. It requires:

- `spec_valid(s)`: `well_formed`, a nonempty legal input domain, and defined output formulas on every legal input.
- `f32_launch_valid(s, l)`: a supported target profile, a valid ASCII symbol not using the reserved `L_` namespace or `_`, block and grid `[1,1,1]`, zero static/dynamic shared memory, no shared regions or tensor maps, no symbolic dimensions or scalars, and ordered pointer parameters matching the F32 buffers in declaration order, under the 32,764-byte argument ceiling.
- `kernel_program_valid(p, l)`: register/instruction legality for the target, conservative virtual-register word budget, valid loop register annotations, unique scoped labels, and every line in the lowered body (including untaken paths) within `spec_supported_inst`.
- Physical realizability: every legal `InputState` has some `ThreadContext` and memory image satisfying `kernel_binding` with 4-byte-aligned, rank-one contiguous F32 buffers in disjoint byte ranges and readable cells initialized to their input bits. This is an existence obligation, not a restriction on legal inputs.
- Universal execution: for every `kernel_binding`, the deterministic trace reaches a finite normal return with permitted accesses and exactly one store per unprotected required output coordinate and none elsewhere. `kernel_return` checks two obligations on the **same** observation of final memory and trace events:
  - For `ExactAlgebraic`, `f32_transport_algebraic` requires finite output bits that decode to the defined ideal formula at every coordinate, including protected `InOut` state. This equality is specific to non-rounding F32 transport, not a rule for rounded arithmetic.
  - `run_obligations` independently requires effects, accumulator precision and each output's numeric policy. `ExactBitwise` requires `ExactBits` and equality to the defined canonical encoding.

For `y[0] = x[0]`, storing constant `+0` at input `+1` meets a budget of `abs_tol = 0`, `rel_tol = 1`, `scale = Exact`, but violates the formula. At input `−0`, storing `+0` preserves the algebraic value but changes the bits; copying preserves both zero encodings. These are trace controls, not a general copy theorem.

The operational subset has one thread in one CTA, no interleavings, collectives, synchronization, shared memory, TMA or symbolic dimensions. Unlike CLI inspection, which also accepts matrix examples, satisfaction requires pointer-only rank-one F32 buffers. There is no floating arithmetic or narrowing: F32 is fixed for bit transport, not selected by a caller. `lemma_kernel_progress` rules out faults and divergence at the finite bound, `lemma_kernel_outcome` fixes the unique endpoint, and non-vacuity lemmas construct legal inputs and executions. Exclusion from the modeled subset is a scope boundary, not a hardware counterexample.

In the private [singleton F32 copy proof](../certified/src/effects_tests/copy.rs), `lemma_copy_satisfies_spec` proves `kernel_satisfies_spec` for the structured specification, program and launch of `y[0] = x[0]`. The proof covers every legal input and binding. `copy_examples` constructs one `OpSpec` and one `KernelProgram` with a `CoreLaunch` for each of SM90a and SM120a, showing that both instances are inhabited. This is not a general checker or a proof of source parsing or hardware behavior. No CLI or issuer consumes the theorem.

## Numerical assumptions and target profiles

`hardware_numerics` contains declarative model assumptions selected only by `TargetArch` through `spec_hw_profile`:

- [scalar.rs](../hardware_numerics/src/scalar.rs) defines PTX scalar outcomes on finite operands. Rounding relations require an explicit `.rn`; they do not model contraction or reassociation of unqualified add/sub/mul. Nonfinite or unsupported inputs and overflow yield explicit `Unsupported`/`Exceptional` outcomes, not silently rounded values.
- [tensor.rs](../hardware_numerics/src/tensor.rs) defines the finite BF16 dot enclosure conditional on the selected profile. PTX 8.7 does not specify accumulation order, rounding or subnormal handling for this operation, so the physical assumption is that in the guarded range the device produces a finite F32 within the profile bound. Calibration must check cancellation, subnormal anchors, signed zeros, large C and the overflow boundary per target; this is not a proof about silicon.
- [fragments.rs](../ptx_semantics/src/fragments.rs) relates one converged warp's `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` banks to simultaneous F32 register writes, with explicit coverage and term lemmas. It does not schedule lanes or model WGMMA.
- [attention.rs](../certified/src/attention.rs) provides conditional reduction, masking and denominator lemmas, not a PTX execution or error-bound proof.

[certified/src/profile.rs](../certified/src/profile.rs) constructs the executable profile and proves it equals `spec_hw_profile` for the target. The verified components in `certified` support numerical envelopes, affine/Farkas bounds, partition/swizzle/span facts, operand checks and related algebra, but there is no end-to-end theorem from a CLI input to kernel satisfaction or assembly authorization.

## Optional tools

`tools/ptx-dsl` is the zero-dependency `verikernel-dsl` authoring API. It emits PTX only. Shared-memory declarations derive element width from the PTX type (`b8`, `b16`, `b32`, `u32`, `f32`, `b64`) and check size, alignment and cumulative footprint before mutating the builder; `declare_shared`, `Mbarrier::declare` and `SwizzledTile::declare` return errors on invalid or overflowing layouts. Its output is untrusted, and launch metadata must not be trusted from builder counters. [PUBLIC_API.rs](../../tools/ptx-dsl/PUBLIC_API.rs) is generated from rustdoc JSON by [gen_dsl_api.py](../../tools/ptx-dsl/gen_dsl_api.py).

`tools/ptx-sim` is a CPU PTX simulator and numerical codec/experiment package. It simulates concrete PTX and tensor-map launches, includes scoped-call and multi-rank view models over reusable buffers, and checks historical calibration data. Its parser rejects lossy directives, decimal floating literals and unsupported headers/qualifiers rather than silently dropping instructions. CPU experiments in `tools/ptx-sim/tests/` assemble generated Hopper and Blackwell GEMM and causal GQA kernels with `ptxas` and compare simulated outputs against independent `f64` references and mutation controls. Simulator, calibration and experiment results diagnose examples; they cannot establish a proof, issue a verdict or authorize a kernel.
