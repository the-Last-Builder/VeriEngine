# VeriKernel architecture in this checkout

For changes to the architecture, start with the [approved target](../../docs/verikernel.md) and [acceptance plan](../../docs/verikernel-execution.md). The package graph, local search and CLI below describe existing behavior. They are not the design for the new checker.

VeriKernel separates human-reviewed declarative specifications from Verus-verified algorithms and untrusted input tools. The public scalar checker combines verified algorithms and canonical PTX emission. There is no assembly or deployment path. `verikernel-cli` only inspects frozen inputs.

## Core crate graph

| Crate | Responsibility |
|---|---|
| `verimath-model` | Exact numbers and completed reals, `OpSpec`, legality, definedness, effects, numeric semantics and general rounding theory. |
| `verimath-check` | Finite arithmetic and bounds, rounding cells and algebraic algorithms, with their refinement proofs. |
| `verimath` | Ordinary Rust functions over typed values. Freezes an `OpSpec` and exposes input, output and math positions without running the body again. |
| `verimath-macros` | Generates the typed interface from a Rust signature and the output names. No interpretation of function bodies. |
| `verikernel` | Ordinary Rust construction of `KernelProgram` and `CoreLaunch` against typed math ports. No checker or simulator. |
| `verikernel-model` | `launch::CoreLaunch`, `hardware` profiles and scalar and BF16 outcomes, virtual registers, target legality, lowering and encoding relations, execution and observations, satisfaction and warp fragments. |
| `verikernel-format` | Canonical math, program and launch bytes and structural `lower_ptx`, `encode_ptx` and `emit::lower_and_encode_ptx` with correspondence proofs. |
| `verikernel-check` | Verified scalar decision, access binding, physical integer reasoning, layout, resource, span, operand and concurrency checks, target profile construction and conditional reduction bounds. |
| `verikernel-cli` | Thin, untrusted input parsing and I/O: Rust math + manifest freezing, launch binding, straight-line PTX parsing and `INSPECT ONLY · not verified` output. |

Only the two models are declarative: data, `spec fn`s, `proof fn`s and ghost declarations, no executable `fn` even under `cfg`. The checkers and format crate implement verified algorithms with no caller preconditions on public executable entrypoints. Their existence is not a kernel verdict.

Direct dependencies:

- Each verified root uses `vstd`. `verimath-model` has no other dependency.
- `verimath` uses `verimath-model` and `verimath-macros`. The macro crate uses `proc-macro2`, `quote` and `syn` 2 with `full`, `parsing`, `printing` and `proc-macro`, without defaults. No verified root consumes either author crate.
- `verimath-check` and `verikernel-model` each add only `verimath-model`. Neither may depend on the other.
- `verikernel` depends only on `verimath`, `verikernel-model` and `verikernel-format`. It is not a verified root.
- `verikernel-format` depends directly on both models. It cannot call either checker.
- `verikernel-check` consumes both models, `verimath-check` and `verikernel-format`.
- `cli` uses `verimath-model`, `verikernel-model`, `clap`, `serde`, `serde_json` (with `float_roundtrip` and `raw_value`) and `syn` (default features disabled, `full,parsing`). It does not depend on the checkers, format crate, either optional tool or VeriEngine.
- `tools/ptx-dsl` has no dependencies, including in tests.
- `tools/ptx-sim` depends normally only on `verikernel-model`; its dev-dependencies are `verikernel-dsl`, `serde`, `serde_json` (with `float_roundtrip`) and `sha2`. It has no runtime or verifier dependency, and no core crate depends on it.

## Typed PTX

`verikernel::build` opens a [frozen function](opspec-semantics.md#typed-rust-functions) and a fresh kernel together. `op.ports()` supplies typed ABI positions. `op.math()` supplies immutable graph references, not a second copy of the formula. `Launch::scalar` binds one pointer per buffer by ordinal; writing a result back to an input keeps its parameter. Only the external entry symbol is a user-provided string.

A register is a reusable destination. A definition is its value immediately after a particular instruction. Pass a definition as a source, or reuse `def.reg()` as a destination. An in-place instruction reads all operands before replacing the destination. Reusing an old definition as an operand reports both statement positions; observing it later still refers to its original definition. Ordinary Rust helpers can take the same owner lifetime as the builder.

```rust
let word = k.ld_global_f32(dst, addr)?;
k.hint(word).represents(op.math().x, [0]);
let result = k.fma_rn_f32(word.reg(), word, one, eps)?;
k.hint(result).represents(op.math().y, [0]);
```

`Submission::frames()` gives the canonical operator, program and launch slices. `hints()` borrows those exact bytes and a separate ordered list of suggestions about ideal scalar results. Removing or changing the suggestions cannot change the submitted instructions or their encoding. A suggestion is neither an assumption nor proof. See the [complete examples](../dsl/tests/scalar.rs).

The [typed grid example](../dsl/tests/grid.rs) constructs one-dimensional indices and byte addresses without strings. Predicates and [guarded regions](../dsl/tests/guard.rs) use typed definitions. A branch-local definition cannot escape as a dominating value. A write on either arm invalidates an incoming definition of that register at the join. Unsupported branch-local observations are reported at finalization and never erase a branch. A [counted loop](../dsl/tests/loops.rs) passes initialized physical registers, not mathematical values, through the header and exit. The body can write listed carries and locals; changing an invariant or replacing a carry with a different physical register is an authoring error. A zero-trip exit sees the initial values. The standalone `tools/ptx-dsl` exercises additional schedules for experiments; it is not a second source of certification inputs.

[`shfl_bfly_f32`](development.md#full-warp-exchange) takes an initialized F32 definition, a destination and a five-bit immediate. Its outputs are new physical definitions, including for an in-place exchange. Typed packed fragments and static shared declarations can also be frozen, but their construction is not a satisfaction theorem.

## Scalar verdict

[`verify`](../check/src/scalar/verdict.rs) decodes complete frames, checks the graph, policies, ABI and register declarations and lowers once. The executable checker accepts bounded, static one-dimensional launches on `sm_90`, `sm_90a`, `sm_120` and `sm_120a`. It handles positive static rank-one F32 buffers (including [old-value intervals](../../verimath/check/src/graph/domain.rs) containing zero on readable buffers) and scalar pointer and index arithmetic, loads, stores, moves and nearest-even FMA. It resolves output formulas by declaration and coordinate, not by name, instruction template or a distinguished output. Structured regions may branch on unsigned predicates and iterate using a counted loop. Static admission checks both arms and loop annotations even when execution skips them.

[Dynamic replay](../check/src/scalar/replay.rs) maintains both a physical PC and the number of transitions already taken. A [jump](../check/src/scalar/control.rs) consumes one transition and lands on the label, not on the following instruction. The comparison reads the current induction and limit registers on each visit. Running out of the shared launch budget is inconclusive, even after the last required store. A completed run must fetch `Ret`. Annotations cannot supply initial values, establish progress or bypass wrapping machine arithmetic. A top-level observation uses the actual defining PC after any intervening regions; a nested PC with the same numeric ordinal cannot satisfy that request.

The [ledger](../check/src/scalar/ledger.rs) replays actual coordinates in CTA order. It retains pairs of written cells and values, not a full copy of the register file per thread. A successful proof establishes return, disjointness and coverage before comparing the **common** completed image. Separate input and output roles exclude cross-thread read/write interference; multi-thread `InOut` lacks this proof and cannot pass. A unit launch retains its in-place and numerical refutation rules. Charging the complete grid before replay bounds both linear visits and pairwise store comparisons. This explicit algorithm is not a symbolic proof for arbitrary tensor extents.

The [grouped replay](../check/src/scalar/replay/group.rs) selects full physical warps whenever the lowered program contains `shfl.sync.bfly.b32`, even on an untaken arm. After the ordinary preparation limits, a CTA width not divisible by 32 returns `PartialWarp`. Only mask `0xffffffff`, clamp 31 and offsets 0 through 31 are admitted. Each round fetches at one common PC, reads the entire old source vector and updates physical and ideal lanes together. Equal PCs alone do not identify a generation: all members reach it through the same sequence of rounds. A divergent successor, incomplete participation or fuel exhaustion cannot pass. Every fetch, including return, costs 32 lane fetches. [Group assembly](../check/src/scalar/assembly/group.rs) proves ownership from actual events in one family of endpoints; it does not promote grouped collisions or gaps to isolated-lane refutations.

- `Pass(CheckedKernel)` binds the borrowed frames and owned PTX to the **same** specification, program and launch. The proof requires `kernel_satisfies_spec` and `spec_ptx_refines_program`. `frames()` preserves the three identities; `emit()` borrows the exact checked bytes. A proof of an algebraic ideal never replaces a separate bound on the rounded value.
- `Fail(Violation)` requires a valid specification and a proved violation. [Grid counterexamples](../check/src/scalar/refutation.rs) show duplicate committed stores by distinct threads or an unwritten required cell on the legal zero input. Unit cases include a missing store or different ideal value at zero and exclusion of every F32 word at an output on the all-ones input. An unproved formula, out-of-range address calculation or inaccurate approximation is not itself a counterexample.
- `Invalid` reports malformed input or invalid declarations. `Inconclusive` reports insufficient support, capacity or evidence, including unsupported bitwise comparisons. Neither authorizes emission. The checker limits each frame to 16 MiB and caps combined projection and repeated symbol work before lowering. This is separate from the codec's capacity, not a total heap bound.

[Reference projection](../../verimath/check/src/graph/formula.rs) uses a shared flat prefix for pointwise formulas. A scoped walk evaluates finite indexing and real sums or folds, also when nested in arithmetic. It preserves the current coordinate, binders and original magnitude. Empty seeded folds check the skipped step's type without evaluating it. No identity is guessed for a seedless sum. An intermediate can represent a scaled and shifted [ordered sum](../../verimath/check/src/numerics/affine/mod.rs) of regularly strided old cells, or of corresponding pairs of cells. Each product axis has its own origin and stride. Equality requires matching terms, not just a matching count. An indexed root goes straight to scoped evaluation. On a single-thread mismatch, the checker keeps the first projected value and proves definedness only for the remaining coordinates. An undefined suffix cannot produce a counterexample. The comparison is sufficient, not complete. A proof can stop earlier on depth, projection work or coefficient limits.

[FMA transfer](../check/src/scalar/float.rs) tracks the absolute error separately from an envelope on the realized word. An untouched cell can use its declared range. A reload instead inherits the stored realization. The checker uses either a representable trial or a [magnitude-based rounding radius](../check/src/scalar/rounding.rs); it does not assume finite arithmetic from finite operands. An over-budget bound does not prove that an output violates the policy.

[Suggestions](../check/src/scalar/guidance.rs) are optional shortcuts for reference projection. Up to 64 observations on matching frame bytes are considered in defining-statement order. A proposal must name the actual destination. The bounded dependency walk must prove the reference and agree with the replayed ideal at that definition. Reuse is keyed by exact mathematical value and coordinate. A changed final expression falls back to a full projection, with no loss of its independent budget. Successful reuse preserves the no-hint choice between flat prefixes and scoped walks: skipped visits count toward that choice, not toward measured work or the actual cap. A pointwise parent of an indexed or recurrent term would have paid for both traversals. No observation grants precision, memory permissions, return, coverage or a verdict. `Report::work` records the first structural, unresolved and downstream disagreement diagnostics, hint (`sparse_nodes`), flat (`dense_nodes`) and scoped (`expanded_nodes`) visits, and reuses. Flat and scoped visits share a single ceiling of 16,777,216, regardless of evaluation order. Hint visits are charged separately. It is not proof evidence. See [the external comparison](development.md#ordinary-rust-consumers).

## Structural lowering and canonical encoding

Each version 1 object has a distinct tag and little-endian fields. A reader accepts exactly one complete canonical encoding: unknown tags, unsupported versions, truncation and trailing bytes are errors. Freezing then reading preserves the original fields; reading then freezing recovers the original bytes. The 128 MiB cap per object includes framing and does not bound decoded heap size.

| Object | Operations | Preserved identity |
|---|---|---|
| [`S`](../format/src/operator.rs) | `freeze_spec`, `read_spec` | Domains, node order, both result ordinals, output definitions, exact dyadic representations, policies and effects. Extent paths permit 64 nested constructors. |
| [`P`](../format/src/program.rs) | `freeze_program`, `read_program` | Register banks, ordered statements, sites, branch and loop structure, annotations, typed operands, qualifiers and immediate bits. Uses the lowering limit of 64 control levels. |
| [`L`](../format/src/launch.rs) | `freeze_launch`, `read_launch` | Target, names as raw bytes, parameter order, geometry, resource limits and tensor axes. |

Structural identity does not imply semantic validity. For instance, an out-of-range node reference can be frozen and read unchanged. A consumer must still check the graph and bind the *approved* specification to the actual program and launch.

[PTX lowering](../format/src/emit.rs) exposes three operations with no caller preconditions:

- `lower_ptx(&CoreLaunch, &KernelProgram) -> Result<VerifiedPtxModule, EmitError>`
- `encode_ptx(&CoreLaunch, &KernelProgram) -> Result<Vec<u8>, EmitError>`
- `emit::lower_and_encode_ptx` returns both products from the same lowering for byte binding.

They succeed exactly when `spec_program_emittable` holds: valid PTX symbols and launch declarations, label space below `u32::MAX`, and structured control flow within `MAX_STMT_DEPTH` (64 nested branches or loops). `lower_ptx` proves `spec_ast_refines_program` (exact structured-to-flat lowering, metadata and label accounting), unique labels, resolved branch targets, and a non-empty line sequence ending in `ret`. `encode_ptx` returns the exact PTX 8.7 bytes of `spec_encode_ptx_module` and proves the `spec_ptx_refines_program` correspondence. Rejection is structural and does not assert anything about execution safety or operator correctness. Successful encoding is not authorization to assemble or deploy.

`CoreLaunch` is the sole entry-name and target authority for both lowering and encoding; `KernelProgram` carries register counts and the structured body only. `AddRnF32`, `SubRnF32` and `MulRnF32` encode `add.rn.f32`, `sub.rn.f32` and `mul.rn.f32`. The old implicit-rounding variants were removed, not reinterpreted. Unqualified PTX may permit contraction and is not an alias for these instructions.

[Label encoding](../model/src/encoding.rs) maps zero to `L_DONE` and positive IDs to `L_` followed by decimal digits without leading zeros. `lower_ptx` starts at one. `lemma_printed_label_namespace` lifts unique definitions and resolved branches from numeric IDs to these exact tokens and proves disjointness from entry, parameter and shared names. The encoder reserves `L_DONE` and `L_` followed solely by one or more digits, not every `L_` prefix. This proof concerns the structured module, not arbitrary PTX text.

## Counted-loop execution

[lemma_counted_loop](../model/src/counted_loop.rs) follows the flat `WhileLtU32` steps from the header through the exit label, not the instruction after it. It needs the lowered layout, unique labels, a well-formed header state with a declared predicate and initialized induction and limit registers, a positive stride and a mathematical final index within `u32`. For a nonempty body entered by the loop, prove `body_progress`: each reachable body entry must reach the increment in finitely many successful steps inside the body, preserving the induction and limit values in the same context.

The negated branch falls through when `iv < limit`. Each trip costs three header steps and two back-edge steps plus the actual body steps. The final test and exit label cost four steps even for zero trips. These are model steps, not cycles. [Controls](../model/src/counted_loop/controls.rs) include a body that changes the predicate and divergent empty loops with zero or wrapping stride. The theorem does not establish body progress, memory permissions or a kernel return on its own.

## Local indexed F32 access search

[bind_ptx](../check/src/access.rs) takes a launch, structured program and PTX bytes. Structural errors return `Err(EmitError)` before byte comparison. `Ok(None)` means the supplied bytes differ from the complete canonical encoding, including declarations and the final newline. `Ok(Some(bound))` establishes `bound.rep` for those inputs: the private module is both a refinement of the program and the source of those exact bytes. Every refining module encodes identically. `BoundPtx` owns that lowering, not the input bytes. It does not parse PTX.

Reuse `bound.find_access(query, hints)` without lowering or encoding again. Neither operation has caller preconditions. For every represented program and any `&[[u32; 6]]` candidates, the search returns `Some(site)` exactly when an `access_at` site exists for the independent `AccessQuery` (base, index register, stride and load/store direction). The returned site satisfies `access_at`; `None` excludes only that pattern. The three adjacent instructions convert the index for unit stride or multiply it wide by an immediate, add a base and load or store one global F32. Registers must be declared and the three 64-bit registers distinct. Each `[start, base_rd, index_r, stride, tmp_rd, addr_rd]` suggests a zero-based flat line and operands. A validated candidate can select a later occurrence. Empty, unsuccessful or oversized batches (more than 64 records) leave a complete scan.

`lemma_access_at_steps` requires execution at the site with a well-formed state, matching register counts and initialized base and index. The [scalar steps](../model/src/address.rs) compute the address modulo 2⁶⁴. The third step can fault on range, alignment or missing data without committing an event. A successful access does not establish reachability, non-wrapping arithmetic, buffer permission or coverage.

## Declared-grid satisfaction

For scalar programs with or without structured regions, [`scalar::prepare`](../check/src/scalar.rs) reads the three exact frames, indexes the outputs and checks the static F32 domain, numerical declarations, launch, register use and target restrictions. The returned module supplies both the execution lines and the canonical PTX bytes. Its binding includes the submitted objects: different site IDs can produce the same PTX, and changing the numerical contract need not change a single instruction. Preparation does not prove safe accesses, defined formulas or functional correctness. Its output is ordinary data, not assembly authorization.

[`lemma_f32_buffers_binding`](../model/src/satisfaction/binding.rs) constructs a binding for each valid input under the F32 ABI when every buffer has rank one and length `1..=2^32`. Lengths may differ. Only the parameter maps and initial bytes are shared. Neither the constructed layout nor its initial coordinates restrict execution.

[model/src/satisfaction.rs](../model/src/satisfaction.rs) defines `kernel_satisfies_spec(s, p, l)` independently of the CLI and of `encode_ptx`. It requires:

- `spec_valid(s)`: `well_formed`, a nonempty legal input domain, and defined output formulas on every legal input.
- `f32_abi_valid(s, l)`: a supported target profile, valid symbols outside `L_` and `_`, zero static/dynamic shared memory, no shared regions or tensor maps, no symbolic dimensions or scalars, and ordered pointer parameters matching rank-one F32 buffers under the 32,764-byte argument ceiling.
- [Grid geometry and register charge](../model/src/geometry.rs): a constant grid of 1 to 2³¹−1 CTAs, each with 1 to 1,024 threads, subject to the target cap. Both `y` and `z` extents are one. Per-thread virtual words times the block width must fit the CTA register budget.
- `kernel_program_valid(p, l)`: register/instruction legality for the target, conservative virtual-register word budget, valid loop register annotations, unique scoped labels, and every line in the lowered body (including untaken paths) within `spec_grid_inst` (scalar support or the full-width butterfly).
- Physical realizability: every legal `InputState` has some `f32_binding` with 4-byte-aligned contiguous F32 buffers in disjoint byte ranges. Every readable cell contains its input bits. This is an existence obligation, not a restriction on legal inputs.
- Universal execution: start again with **any** binding, initial image and family of numerical requests indexed by thread and dynamic operation. Derive every context from the declared grid, target and shared parameters. [Grid return](../model/src/satisfaction/grid.rs) selects the service domain **before** choosing endpoints. A multithread launch with a shuffle site requires a [joint return](../model/src/satisfaction/grid/joint.rs); other launches use ordinary returns. Both require finite normal returns from that common input, permitted accesses, no overlapping accesses between threads where either writes, exactly one store occurrence to every required location, and no other stores. Both comparisons use **one completion**:
  - The [ideal folds](../model/src/ideal/grid.rs) must be defined along the actual physical steps. For `ExactAlgebraic`, compare the completed ideal image, including protected `InOut` state, with the formula on the original input. Arithmetic uses exact pre-step values and finite immediate bits. Moves, selects, stores and loads propagate those values. There is no second choice of control flow, addresses or inputs.
  - `run_obligations` checks physical effects, fixed F32 accumulator precision and each output's immutable numeric policy on the actual final bits and events. `ExactBitwise` requires `ExactBits` and equality to the defined canonical encoding. A bounded policy uses the original formula, not the ideal execution as its reference.

### Single-thread satisfaction subset

[`lemma_unit_satisfaction`](../model/src/satisfaction/grid.rs) proves equivalence in both directions for one thread in one CTA. The unit formula uses `f32_launch_valid`, physical realizability via `kernel_binding`, and normal `kernel_execution` for every binding and choice stream. The executable verifier uses this equivalence; it does not have a separate acceptance predicate.

For transport-only programs, `lemma_transport_outputs_match` proves the ideal condition equivalent to decoded equality once the physical effects proof establishes initialization. For `y[0] = x[0]`, storing constant `+0` at input `+1` meets a budget of `abs_tol = 0`, `rel_tol = 1`, `scale = Exact`, but violates the formula. At input `−0`, storing `+0` preserves the algebraic value but changes the bits; copying preserves both zero encodings. These are trace controls, not a general copy theorem.

The grid subset admits the full-width butterfly through joint execution only. It excludes other collectives, barriers, shared memory, TMA and symbolic dimensions. Unlike CLI inspection, which also accepts matrix examples but no arithmetic, satisfaction admits `add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `fma.rn.f32` and `max.f32`. Approximate functions and BF16 remain excluded even on untaken paths. Exclusion is a scope boundary, not a hardware counterexample.

[Scalar steps](../model/src/operational/scalar.rs) use the launch target and actual pre-step operands. Each successful arithmetic instruction consumes one request, including on loop revisits. Every permitted code can be requested; an out-of-set request selects only an allowed code. Unsupported or empty outcomes and exceptional results fault. `lemma_dynamic_replay` represents per-step requests by one stream for all prefixes. Execution is deterministic for a fixed context; `lemma_kernel_execution_choices` covers arbitrary stream changes. `lemma_kernel_progress` rules out faults and divergence, `lemma_kernel_outcome` fixes the endpoint for that context, and non-vacuity lemmas construct legal inputs and executions.

In [trace controls](../model/src/ideal/controls.rs), `(1 + 2⁻²⁴ − 1) × (−1)` rounds first to one, then to `+0`, then to `−0`, while its ideal value is `−2⁻²⁴`. In the [contraction control](../model/src/operational/scalar.rs), separately rounded `(1 + 2⁻²³) × (1 − 2⁻²³)` followed by adding `−1` produces `+0`, which the fused instruction excludes. In another control, `1 × 1 + 2⁻²⁴` rounds to one. A following maximum with one and a store preserve the ideal increment even though the physical operands tie. Replacing the addend with zero gives the same stored bits and still meets the absolute budget `2⁻²⁴`, but loses the required ideal value. These controls start with initialized registers, not complete arithmetic kernels.

Private singleton F32 theorems prove `kernel_satisfies_spec` for every legal input, binding and choice stream. `copy_examples`, `indexed_copy_examples` and `fma_examples` construct the structured specifications, programs and launches for both SM90a and SM120a. They do not verify source parsing or hardware behavior, and no CLI or issuer consumes them.

- [Copy](../check/src/effects_tests/copy.rs): `lemma_copy_satisfies_spec` proves `y[0] = x[0]`. The four instructions copy the input bits unchanged, including either signed zero.
- [Indexed copy](../check/src/effects_tests/copy/execution.rs): `lemma_indexed_copy_satisfies_spec` proves the same formula at index zero. For either immediate, the example binds the `encode_ptx` output once and finds the triples starting at lines 3 and 6 on that same binding for arbitrary candidates. The execution proof uses those sites to establish events at steps 5 and 8. With index one, a legal binding with initialized words at 4 and 8 reads at 8, writes outside both buffers at 12 and returns. This disproves satisfaction despite both local matches.
- [Shift](../check/src/effects_tests/fma.rs): `lemma_fma_satisfies_spec` proves `y[0] = x[0] + 2⁻²⁴` with absolute error at most `2⁻²⁴`. Seven instructions load both pointers and the input, set two constants, compute `fma.rn.f32` and store the result. Replacing the addend with zero still meets that budget on every input but violates the ideal formula. At input one both programs return after storing one. Tightening only the budget to `2⁻²⁵` rejects the original program there despite its correct ideal result.

## Conditional grid results

For a satisfying launch without a collective site, the [service theorems](../model/src/satisfaction/schedule.rs) first bound raw service counts and exclude foreign conflicting accesses, including attempted accesses. They require neither a supplied replay witness nor a visibility premise for that exclusion.

With [conditional visibility](../model/src/hazards/conditional.rs), prefixes are fault-free, including open attempts. A visible prefix, even the empty one, has a finite completion extending its existing views and requests. On return the [requested observation](../model/src/satisfaction/grid/observation.rs) counts all actual events and checks the physical and ideal results on the synchronized image, not a thread's terminal view. Existence of an extension does not force service. For a history of visible schedules of nondecreasing length, eventual completion requires a later increase whenever a thread is absent or can advance. The history may stutter or use different requests across prefixes.

For a satisfying multithread launch containing a butterfly, [`lemma_bound_family`](../model/src/satisfaction/grouped/progress.rs) extracts physical rounds, final bytes, lane endpoints and ideal words for any prescribed binding and choice stream. [Whole-warp service](../model/src/satisfaction/grouped.rs) may choose any ready warp. Each admissible prefix satisfies the service bound and excludes conflicting attempts. Well-formed initial memory gives [load visibility](../model/src/satisfaction/grouped/access.rs) within this disjoint global-memory model. A finished schedule recovers the same endpoints; eventual stable completion additionally requires aggregate service while pending. Stutters are not a latency bound. This does not model CTA shared-memory visibility.

The private [vector theorem](../check/src/effects_tests/copy/formation.rs) proves `kernel_satisfies_spec` for one F32 element per thread through 2³² elements, with target instances on SM90a and SM120a. The [trace](../check/src/effects_tests/copy/vector.rs) loads at step 7, stores the same bits at step 10 and returns at step 11. Local permission alone cannot exclude collisions: with two CTAs of width 33 and stride 32, threads 32 and 33 both store to element 32 and nobody writes element 65. The theorem refutes satisfaction at that stride.

## Analytic rounding

[Completed reals](../../verimath/model/src/analysis.rs) represent a number by its strict lower bounds. A nonempty family of well-formed cuts with an upper bound has a supremum; a cut admits arbitrarily fine dyadic enclosures. The [square root](../../verimath/model/src/analysis/root.rs) is the unique nonnegative root. The [exponential](../../verimath/model/src/analysis/exponential.rs) is positive and satisfies `exp(x - y) * exp(y) = exp(x)` for all well-formed signed arguments. The [logarithm](../../verimath/model/src/analysis/logarithm.rs) is defined exactly on positive inputs and is inverse to the exponential. These are mathematical identities, not laws for sequences of rounded instructions.

[Nearest-even rounding](../../verimath/model/src/rounding/interval/completed.rs) compares the exact result to all finite F32 words. It gives `0x3db504f3` for `1/sqrt(128)` and `0x3fb8aa3b` for `1/ln(2)`. Strict midpoint bounds suffice for these two values. The lower midpoint of the first cell instead rounds to its even predecessor, `0x3db504f2`.

The [native-point agreement proofs](../../verimath/model/src/analysis/native.rs) relate the completed operations to the current native evaluator in both directions for signed `exp`, positive-input `log` and nonnegative-input `sqrt`. They establish equality when the result is a native point, not existence of a native point for every completed result.

The executable functions in `verimath_check::numerics` take closed dyadic input intervals. No caller proof is needed.

- [exponential::exp_bounds](../../verimath/check/src/numerics/exponential.rs) encloses `exp` on nonnegative inputs using the requested Taylor degree and outward rounding. The tail bound requires `2 * hi <= degree + 2`; work is linear in the requested degree.
- [rounding::f32_cell](../../verimath/check/src/numerics/rounding.rs) computes adjacent midpoints for positive finite words with two finite neighbors. `inverse_sqrt_rounds_to(input, word)` checks strict product inequalities. `inverse_log_rounds_to(input, word, degree)` bounds the two exponentials of reciprocal midpoints. A true result certifies the cast and code at **every** argument, not only at the endpoints.

`None` or `false` supplies no counterexample. Invalid domains, arithmetic capacity, insufficient precision, unsupported words and ties can all prevent certification. These checks do not parse formulas or establish PTX execution. The [current OpSpec evaluator](opspec-semantics.md#defined-ideals-quantization-and-exact-bits) still asks for native witnesses for its partial operations.

## Numerical assumptions and target profiles

The [hardware module](../model/src/hardware/mod.rs) contains declarative model assumptions selected only by `TargetArch` through `spec_hw_profile`:

- [scalar.rs](../model/src/hardware/scalar.rs) defines PTX scalar outcomes on finite operands. Rounding relations require an explicit `.rn`; they do not model contraction or reassociation of unqualified add/sub/mul. Nonfinite or unsupported inputs and overflow yield explicit `Unsupported`/`Exceptional` outcomes, not silently rounded values.
- [FMA](../model/src/hardware/scalar/rounding.rs) and [binary arithmetic](../model/src/hardware/scalar/rounding/binary.rs) have unique nearest-even F32 results for finite operands and a castable exact result. Instruction zero signs need not equal the canonical mathematical cast of exact zero. `lemma_max_singleton` needs only finite operands; `max.f32` selects `+0` over `−0`.
- [tensor.rs](../model/src/hardware/tensor.rs) defines the finite BF16 dot enclosure conditional on the selected profile. PTX 8.7 does not specify accumulation order, rounding or subnormal handling for this operation, so the physical assumption is that in the guarded range the device produces a finite F32 within the profile bound. Calibration must check cancellation, subnormal anchors, signed zeros, large C and the overflow boundary per target; this is not a proof about silicon.
- [warp::mma_step](../model/src/warp.rs) models one `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` collective. Each `Next` applies one allowed [joint write](../model/src/fragments.rs) simultaneously, reading all sources before updating any destination, even when C and D alias. The caller must establish participation of all 32 live lanes at the same dynamic instruction; equal PCs alone do not prove convergence. This is not a scheduler, WGMMA model or extension of `kernel_satisfies_spec`.
- [attention.rs](../check/src/attention.rs) provides conditional reduction, masking and denominator lemmas, not a PTX execution or error-bound proof.

[profile.rs](../check/src/profile.rs) constructs the executable profile and proves it equals `spec_hw_profile` for the target. `lemma_profile_log2_e` ties the actual `1/ln(2)` profile word and its two dyadic bounds to the completed real on every modeled target. This checks the constants, not the behavior of an instruction on silicon. The verified components support numerical envelopes, affine/Farkas bounds, partition/swizzle/span facts, operand checks and related algebra, but there is no end-to-end theorem from a CLI input to kernel satisfaction or assembly authorization.

## Optional tools

[tools/ptx-dsl](../../tools/ptx-dsl/README.md) is the zero-dependency `verikernel-dsl` authoring API. `finish_with_hints()` returns the PTX and static shared byte count of `finish()` plus optional untrusted JSON captured during index, address, guard and loop expansion. Any consumer must rematch provisional body rows against final PTX. No core crate consumes the JSON. Only the typed address candidates above are supported by local search.

Shared-memory declarations derive element width from the PTX type (`b8`, `b16`, `b32`, `u32`, `f32`, `b64`) and check size, alignment and cumulative footprint before mutating the builder; `declare_shared`, `Mbarrier::declare` and `SwizzledTile::declare` return errors on invalid or overflowing layouts. Its output is untrusted, and launch metadata must not be trusted from builder counters. [PUBLIC_API.rs](../../tools/ptx-dsl/PUBLIC_API.rs) is generated from rustdoc JSON by [gen_dsl_api.py](../../tools/ptx-dsl/gen_dsl_api.py).

`tools/ptx-sim` is a CPU PTX simulator and numerical codec/experiment package. It simulates concrete PTX and tensor-map launches, includes scoped-call and multi-rank view models over reusable buffers, and checks historical calibration data. Its parser rejects lossy directives, decimal floating literals and unsupported headers/qualifiers rather than silently dropping instructions. CPU experiments in `tools/ptx-sim/tests/` assemble generated Hopper and Blackwell GEMM and causal GQA kernels with `ptxas` and compare simulated outputs against independent `f64` references and mutation controls. Simulator, calibration and experiment results diagnose examples; they cannot establish a proof, issue a verdict or authorize a kernel.
