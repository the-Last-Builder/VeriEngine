# VeriKernel architecture in this checkout

For changes to the architecture, start with the [approved target](../../docs/verikernel.md) and [acceptance plan](../../docs/verikernel-execution.md). The package graph, local search and CLI below describe existing behavior. They are not the design for the new checker.

VeriKernel separates human-reviewed declarative specifications from Verus-verified algorithms and untrusted input tools. There is no acceptance checker, verdict issuer or assembly path in the core API: `verikernel-certified` exposes verified components and a structural PTX encoder, and `verikernel-cli` only inspects frozen inputs.

## Core crate graph

| Crate | Responsibility |
|---|---|
| `verikernel-spec-model` | Exact integer-polynomial rationals and dyadics, generic `OpSpec` data with independent `well_formed`, domain, definedness, effect and numeric semantics, and physical launch declarations (`CoreLaunch`, `CoreParamKind`, `DimExpr`, tensor-map and shared-memory declarations). |
| `verikernel-hardware-numerics` | Sealed per-target capability and rounding profiles selected by `TargetArch`, conditional scalar PTX outcome relations on finite operands, and the conditional finite BF16 dot enclosure. |
| `verikernel-ptx-semantics` | Canonical virtual-register IR, target/register legality and structured-to-flat lowering, single-thread operational semantics with target-bound scalar outcomes, trace-derived ideal values, finite F32 memory-effect observation, conditional grid replay and completion, the narrow `kernel_satisfies_spec` proposition, PTX 8.7 byte encoding, the structural-correspondence predicate, and BF16 warp-fragment register semantics. |
| `verikernel-certified` | Verus-verified numerical, algebraic, partition/swizzle/span, operand-validation, hardware-profile and conditional attention-denominator components, plus `lower_ptx`, `encode_ptx`, `bind_ptx` and local indexed F32 access search. |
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

`CoreLaunch` is the sole entry-name and target authority for both lowering and encoding; `KernelProgram` carries register counts and the structured body only. `AddRnF32`, `SubRnF32` and `MulRnF32` encode `add.rn.f32`, `sub.rn.f32` and `mul.rn.f32`. The old implicit-rounding variants were removed, not reinterpreted. Unqualified PTX may permit contraction and is not an alias for these instructions.

[Label encoding](../ptx_semantics/src/encoding.rs) maps zero to `L_DONE` and positive IDs to `L_` followed by decimal digits without leading zeros. `lower_ptx` starts at one. `lemma_printed_label_namespace` lifts unique definitions and resolved branches from numeric IDs to these exact tokens and proves disjointness from entry, parameter and shared names. The encoder reserves `L_DONE` and `L_` followed solely by one or more digits, not every `L_` prefix. This proof concerns the structured module, not arbitrary PTX text.

## Counted-loop execution

[lemma_counted_loop](../ptx_semantics/src/counted_loop.rs) follows the flat `WhileLtU32` steps from the header through the exit label, not the instruction after it. It needs the lowered layout, unique labels, a well-formed header state with a declared predicate and initialized induction and limit registers, a positive stride and a mathematical final index within `u32`. For a nonempty body entered by the loop, prove `body_progress`: each reachable body entry must reach the increment in finitely many successful steps inside the body, preserving the induction and limit values in the same context.

The negated branch falls through when `iv < limit`. Each trip costs three header steps and two back-edge steps plus the actual body steps. The final test and exit label cost four steps even for zero trips. These are model steps, not cycles. [Controls](../ptx_semantics/src/counted_loop/controls.rs) include a body that changes the predicate and divergent empty loops with zero or wrapping stride. The theorem does not establish body progress, memory permissions or a kernel return on its own.

## Local indexed F32 access search

[bind_ptx](../certified/src/access.rs) takes a launch, structured program and PTX bytes. Structural errors return `Err(EmitError)` before byte comparison. `Ok(None)` means the supplied bytes differ from the complete canonical encoding, including declarations and the final newline. `Ok(Some(bound))` establishes `bound.rep` for those inputs: the private module is both a refinement of the program and the source of those exact bytes. Every refining module encodes identically. `BoundPtx` owns that lowering, not the input bytes. It does not parse PTX.

Reuse `bound.find_access(query, hints)` without lowering or encoding again. Neither operation has caller preconditions. For every represented program and any `&[[u32; 6]]` candidates, the search returns `Some(site)` exactly when an `access_at` site exists for the independent `AccessQuery` (base, index register, stride and load/store direction). The returned site satisfies `access_at`; `None` excludes only that pattern. The three adjacent instructions convert the index for unit stride or multiply it wide by an immediate, add a base and load or store one global F32. Registers must be declared and the three 64-bit registers distinct. Each `[start, base_rd, index_r, stride, tmp_rd, addr_rd]` suggests a zero-based flat line and operands. A validated candidate can select a later occurrence. Empty, unsuccessful or oversized batches (more than 64 records) leave a complete scan.

`lemma_access_at_steps` requires execution at the site with a well-formed state, matching register counts and initialized base and index. The [scalar steps](../ptx_semantics/src/address.rs) compute the address modulo 2⁶⁴. The third step can fault on range, alignment or missing data without committing an event. A successful access does not establish reachability, non-wrapping arithmetic, buffer permission or coverage.

## Single-thread satisfaction subset

[ptx_semantics/src/satisfaction.rs](../ptx_semantics/src/satisfaction.rs) defines `kernel_satisfies_spec(s, p, l)` independently of the CLI and of `encode_ptx`. It requires:

- `spec_valid(s)`: `well_formed`, a nonempty legal input domain, and defined output formulas on every legal input.
- `f32_launch_valid(s, l)`: a supported target profile, a valid ASCII symbol not using the reserved `L_` namespace or `_`, block and grid `[1,1,1]`, zero static/dynamic shared memory, no shared regions or tensor maps, no symbolic dimensions or scalars, and ordered pointer parameters matching the F32 buffers in declaration order, under the 32,764-byte argument ceiling.
- `kernel_program_valid(p, l)`: register/instruction legality for the target, conservative virtual-register word budget, valid loop register annotations, unique scoped labels, and every line in the lowered body (including untaken paths) within `spec_supported_inst`.
- Physical realizability: every legal `InputState` has some `ThreadContext` and memory image satisfying `kernel_binding` with 4-byte-aligned, rank-one contiguous F32 buffers in disjoint byte ranges and readable cells initialized to their input bits. This is an existence obligation, not a restriction on legal inputs.
- Universal execution: every binding, including every scalar choice stream, must reach a finite normal return with permitted accesses and exactly one store per unprotected required output coordinate and none elsewhere. `kernel_return` requires both of the following on the **same** lines, context, initial state and step count:
  - [ideal_outputs_match](../ptx_semantics/src/ideal.rs) requires a defined fold over the successful physical prefix. For `ExactAlgebraic` it compares every output coordinate, including protected `InOut` state, to the defined formula on the original input. The fold starts with no overrides and follows the fetched instructions, physical selections and addresses. It computes exact sums, differences, products, fused product-plus-sums and maxima on pre-step ideal values, decoding finite immediate bits directly. Moves, selects, stores and loads propagate those values. It supplies no separate control flow or input witness.
  - `run_obligations` checks physical effects, fixed F32 accumulator precision and each output's immutable numeric policy on the actual final bits and events. `ExactBitwise` requires `ExactBits` and equality to the defined canonical encoding. A bounded policy uses the original formula, not the ideal execution as its reference.

For transport-only programs, `lemma_transport_outputs_match` proves the ideal condition equivalent to the original decoded equality after the physical effects proof establishes initialization. For `y[0] = x[0]`, storing constant `+0` at input `+1` meets a budget of `abs_tol = 0`, `rel_tol = 1`, `scale = Exact`, but violates the formula. At input `−0`, storing `+0` preserves the algebraic value but changes the bits; copying preserves both zero encodings. These are trace controls, not a general copy theorem.

The subset has one thread in one CTA, no interleavings, collectives, synchronization, shared memory, TMA or symbolic dimensions. Unlike CLI inspection, which also accepts matrix examples but no arithmetic, satisfaction requires pointer-only rank-one F32 buffers and admits `add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `fma.rn.f32` and `max.f32`. Approximate functions and BF16 remain excluded even on untaken paths. Exclusion is a scope boundary, not a hardware counterexample.

[Scalar steps](../ptx_semantics/src/operational/scalar.rs) use the launch target and actual pre-step operands. Each successful arithmetic instruction consumes one request, including on loop revisits. Every permitted code can be requested; an out-of-set request selects only an allowed code. Unsupported or empty outcomes and exceptional results fault. `lemma_dynamic_replay` represents per-step requests by one stream for all prefixes. Execution is deterministic for a fixed context; `lemma_kernel_execution_choices` covers arbitrary stream changes. `lemma_kernel_progress` rules out faults and divergence, `lemma_kernel_outcome` fixes the endpoint for that context, and non-vacuity lemmas construct legal inputs and executions.

In [trace controls](../ptx_semantics/src/ideal/controls.rs), `(1 + 2⁻²⁴ − 1) × (−1)` rounds first to one, then to `+0`, then to `−0`, while its ideal value is `−2⁻²⁴`. In the [contraction control](../ptx_semantics/src/operational/scalar.rs), separately rounded `(1 + 2⁻²³) × (1 − 2⁻²³)` followed by adding `−1` produces `+0`, which the fused instruction excludes. In another control, `1 × 1 + 2⁻²⁴` rounds to one. A following maximum with one and a store preserve the ideal increment even though the physical operands tie. Replacing the addend with zero gives the same stored bits and still meets the absolute budget `2⁻²⁴`, but loses the required ideal value. These controls start with initialized registers, not complete arithmetic kernels.

Private singleton F32 theorems prove `kernel_satisfies_spec` for every legal input, binding and choice stream. `copy_examples`, `indexed_copy_examples` and `fma_examples` construct the structured specifications, programs and launches for both SM90a and SM120a. They do not verify source parsing or hardware behavior, and no CLI or issuer consumes them.

- [Copy](../certified/src/effects_tests/copy.rs): `lemma_copy_satisfies_spec` proves `y[0] = x[0]`. The four instructions copy the input bits unchanged, including either signed zero.
- [Indexed copy](../certified/src/effects_tests/copy/execution.rs): `lemma_indexed_copy_satisfies_spec` proves the same formula at index zero. For either immediate, the example binds the `encode_ptx` output once and finds the triples starting at lines 3 and 6 on that same binding for arbitrary candidates. The execution proof uses those sites to establish events at steps 5 and 8. With index one, a legal binding with initialized words at 4 and 8 reads at 8, writes outside both buffers at 12 and returns. This disproves satisfaction despite both local matches.
- [Shift](../certified/src/effects_tests/fma.rs): `lemma_fma_satisfies_spec` proves `y[0] = x[0] + 2⁻²⁴` with absolute error at most `2⁻²⁴`. Seven instructions load both pointers and the input, set two constants, compute `fma.rn.f32` and store the result. Replacing the addend with zero still meets that budget on every input but violates the ideal formula. At input one both programs return after storing one. Tightening only the budget to `2⁻²⁵` rejects the original program there despite its correct ideal result.

## Conditional grid results

[grid_return](../ptx_semantics/src/satisfaction/grid.rs) requires conflict-free isolated returns with common parameter maps, local permissions and global store coverage. The ideal and physical comparisons use the same completed bytes. For a single thread the relation agrees with `kernel_return`. It neither validates a multi-thread launch nor extends `kernel_satisfies_spec`.

For fixed or adaptive requests, [conditional visibility](../ptx_semantics/src/hazards/conditional.rs) concerns attempted loads, including faults. Given independent conflict-free isolated returns, replay preserves the actual requests consumed by each thread. [Eventual termination](../ptx_semantics/src/coherence.rs) requires service progress. [Returned projections](../ptx_semantics/src/coherence/observation.rs) preserve event multiplicity and the ideal folds before `ret`; a terminal thread view need not equal the synchronized image.

The private [vector copy proof](../certified/src/effects_tests/copy/vector.rs) assumes an F32 binding and one element per launched thread. With a matching CTA stride and at most 2³² threads, each thread loads its own input at step 7, stores the same bits at step 10 and returns at step 11. Local permission alone cannot exclude collisions: with two CTAs of 33 threads and stride 32, threads 32 and 33 both store to element 32. The [binding construction](../ptx_semantics/src/satisfaction/binding.rs) and [pointwise math](../certified/src/effects_tests/copy/math.rs) are separate from this trace proof.

## Analytic rounding

[Completed reals](../spec_model/src/analysis.rs) represent a number by its strict lower bounds. A nonempty family of well-formed cuts with an upper bound has a supremum; a cut admits arbitrarily fine dyadic enclosures. The [square root](../spec_model/src/analysis/root.rs) is the unique nonnegative root. The [exponential](../spec_model/src/analysis/exponential.rs) is positive and satisfies `exp(x - y) * exp(y) = exp(x)` for all well-formed signed arguments. The [logarithm](../spec_model/src/analysis/logarithm.rs) is defined exactly on positive inputs and is inverse to the exponential. These are mathematical identities, not laws for sequences of rounded instructions.

[Nearest-even rounding](../hardware_numerics/src/scalar/rounding/interval/completed.rs) compares the exact result to all finite F32 words. It gives `0x3db504f3` for `1/sqrt(128)` and `0x3fb8aa3b` for `1/ln(2)`. Strict midpoint bounds suffice for these two values. The lower midpoint of the first cell instead rounds to its even predecessor, `0x3db504f2`.

The executable functions in `verikernel_certified::numerics` take closed dyadic input intervals. No caller proof is needed.

- [exponential::exp_bounds](../certified/src/numerics/exponential.rs) encloses `exp` on nonnegative inputs using the requested Taylor degree and outward rounding. The tail bound requires `2 * hi <= degree + 2`; work is linear in the requested degree.
- [rounding::f32_cell](../certified/src/numerics/rounding.rs) computes adjacent midpoints for positive finite words with two finite neighbors. `inverse_sqrt_rounds_to(input, word)` checks strict product inequalities. `inverse_log_rounds_to(input, word, degree)` bounds the two exponentials of reciprocal midpoints. A true result certifies the cast and code at **every** argument, not only at the endpoints.

`None` or `false` supplies no counterexample. Invalid domains, arithmetic capacity, insufficient precision, unsupported words and ties can all prevent certification. These checks do not parse formulas or establish PTX execution. The [current OpSpec evaluator](opspec-semantics.md#defined-ideals-quantization-and-exact-bits) still asks for native witnesses for its partial operations.

## Numerical assumptions and target profiles

`hardware_numerics` contains declarative model assumptions selected only by `TargetArch` through `spec_hw_profile`:

- [scalar.rs](../hardware_numerics/src/scalar.rs) defines PTX scalar outcomes on finite operands. Rounding relations require an explicit `.rn`; they do not model contraction or reassociation of unqualified add/sub/mul. Nonfinite or unsupported inputs and overflow yield explicit `Unsupported`/`Exceptional` outcomes, not silently rounded values.
- [FMA](../hardware_numerics/src/scalar/rounding.rs) and [binary arithmetic](../hardware_numerics/src/scalar/rounding/binary.rs) have unique nearest-even F32 results for finite operands and a castable exact result. Instruction zero signs need not equal the canonical mathematical cast of exact zero. `lemma_max_singleton` needs only finite operands; `max.f32` selects `+0` over `−0`.
- [tensor.rs](../hardware_numerics/src/tensor.rs) defines the finite BF16 dot enclosure conditional on the selected profile. PTX 8.7 does not specify accumulation order, rounding or subnormal handling for this operation, so the physical assumption is that in the guarded range the device produces a finite F32 within the profile bound. Calibration must check cancellation, subnormal anchors, signed zeros, large C and the overflow boundary per target; this is not a proof about silicon.
- [warp::mma_step](../ptx_semantics/src/warp.rs) models one `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` collective. Each `Next` applies one allowed [joint write](../ptx_semantics/src/fragments.rs) simultaneously, reading all sources before updating any destination, even when C and D alias. The caller must establish participation of all 32 live lanes at the same dynamic instruction; equal PCs alone do not prove convergence. This is not a scheduler, WGMMA model or extension of `kernel_satisfies_spec`.
- [attention.rs](../certified/src/attention.rs) provides conditional reduction, masking and denominator lemmas, not a PTX execution or error-bound proof.

[certified/src/profile.rs](../certified/src/profile.rs) constructs the executable profile and proves it equals `spec_hw_profile` for the target. The verified components in `certified` support numerical envelopes, affine/Farkas bounds, partition/swizzle/span facts, operand checks and related algebra, but there is no end-to-end theorem from a CLI input to kernel satisfaction or assembly authorization.

## Optional tools

[tools/ptx-dsl](../../tools/ptx-dsl/README.md) is the zero-dependency `verikernel-dsl` authoring API. `finish_with_hints()` returns the PTX and static shared byte count of `finish()` plus optional untrusted JSON captured during index, address, guard and loop expansion. Any consumer must rematch provisional body rows against final PTX. No core crate consumes the JSON. Only the typed address candidates above are supported by local search.

Shared-memory declarations derive element width from the PTX type (`b8`, `b16`, `b32`, `u32`, `f32`, `b64`) and check size, alignment and cumulative footprint before mutating the builder; `declare_shared`, `Mbarrier::declare` and `SwizzledTile::declare` return errors on invalid or overflowing layouts. Its output is untrusted, and launch metadata must not be trusted from builder counters. [PUBLIC_API.rs](../../tools/ptx-dsl/PUBLIC_API.rs) is generated from rustdoc JSON by [gen_dsl_api.py](../../tools/ptx-dsl/gen_dsl_api.py).

`tools/ptx-sim` is a CPU PTX simulator and numerical codec/experiment package. It simulates concrete PTX and tensor-map launches, includes scoped-call and multi-rank view models over reusable buffers, and checks historical calibration data. Its parser rejects lossy directives, decimal floating literals and unsupported headers/qualifiers rather than silently dropping instructions. CPU experiments in `tools/ptx-sim/tests/` assemble generated Hopper and Blackwell GEMM and causal GQA kernels with `ptxas` and compare simulated outputs against independent `f64` references and mutation controls. Simulator, calibration and experiment results diagnose examples; they cannot establish a proof, issue a verdict or authorize a kernel.
