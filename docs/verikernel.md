# VeriKernel implementation contract

**Approved target, revision 1. Not a list of available APIs.** Read this before designing or reviewing a change. Use the [execution and acceptance plan](verikernel-execution.md) to select a slice. For what actually exists, use the [checkout map](../verikernel/README.md), [current semantics](../verikernel/docs/architecture.md), [current audit](../verikernel/docs/tcb-and-audit.md) and generated public interfaces at the assigned revision. A design example is not an importable symbol. An old branch, a benchmark, or a local report cannot grant authority to change the contract.

## One definition, one implementation, one judgment

A math author defines a function once. An independent owner approves its frozen meaning. Kernel authors use ordinary Rust helpers and **Typed PTX as the only production authoring path**. They may add readable, untrusted hints beside the implementation. A common verified checker decides whether the actual launch satisfies the approved specification. No kernel author writes a Verus proof. No external PTX parser, compiler output or text round trip is a second certification input. Canonical PTX is an **output**. Text-based diagnosis and standalone experiments remain possible outside certification.

| Frozen object | Authority | Must not depend on |
|---|---|---|
| `S` — Spec | A math module, root function and contract: legal inputs, outputs, old/new state, effects, authorized realizations and numerical policies | Candidate behavior, schedules, hints or proof strategy |
| `P` — Program | Typed instructions, registers, structured control flow, physical sites and semantic component boundaries | Hint validity, names of Rust helpers or preferred proof paths |
| `L` — Launch | Entry, exact target, grid, block, cluster, ABI parameters, storage bindings, shared regions, tensor maps and resources | A second allocator count, inferred input restrictions or caller-selected hardware assumptions |
| `H` — Hints | Replaceable suggestions over observations and a separate local graph using the same math language | Authority to change `S`, `P`, `L`, the obligations or the emitted bytes |

For arbitrary submissions, including arbitrary `H`, prove the following implications at the **executable** boundary, without caller proof preconditions:

```text
verify(S,P,L,H) = Pass(K)  => Satisfied(S,P,L) and BoundTo(K,S,P,L)
verify(S,P,L,H) = Fail(w)  => Violation(S,P,L,w)
BoundTo(K,S,P,L) and emit(K) = B => CanonicalEncoding(P,L,B)
```

`Satisfied` is a separate declarative definition, not the conjunction of checks an algorithm happened to perform. `Pass` requires all obligations. `Fail` needs a checked violation, not a failed tactic or an overly broad bound. Report malformed primary inputs as `Invalid`. Missing support, incomplete evidence or exhausted work is `Inconclusive` with a precise location and remaining condition. An unusable hint is not an invalid kernel. Neither a printable verdict nor deserializing a result can create a `CheckedKernel`.

## What satisfaction must cover

Require a well-formed specification, a nonempty legal domain, defined formulas and a physical realization for **each** legal input. Then quantify over **every** admissible binding, initial state, scalar outcome, schedule and execution under explicit target assumptions. One good allocation or one replay is insufficient. The same fetched instructions, choices, operands, events and completed memory image must establish all five domains:

1. **Contract.** Entry, ABI order and sizes, target features, geometry, register and storage limits, tensor maps and dispatch match. No launch silently narrows `S`. Check instruction legality even on untaken paths as required by the model.
2. **Memory.** Prove addressing, alignment, bounds, initialization, read source, alias permissions and non-interference. Account for actual attempts, including faulting prefixes. Check required writes in both directions: every required location is covered, and every write is authorized. Preserve exact write multiplicity and protected bytes; even a same-value write can be illegal.
3. **Synchronization and progress.** Establish actual participation, ordering, completion, visibility and safe reuse separately. Address, parity or PC equality is not a dynamic identity. Prove fault freedom, deadlock freedom and termination under explicit service assumptions, never by assuming successful completion or a favorable schedule.
4. **Function.** Follow actual physical data flow for the ideal interpretation, including guards, indices, masks, reductions and updates. Compare every required output and next state to the independently specified function on original inputs. Neither matching stores nor an unobserved alternative execution suffices.
5. **Numerics.** Independently establish the realized bits, accumulator precision, rounding, finite ranges and every output's policy. For bounded error use `abs(observed - reference) <= abs_tol + rel_tol * scale`, where `scale` is fixed by `S`, including its original magnitude semantics. Never infer an unlimited allowance from a missing budget. Algebraic equality cannot replace bitwise equality, or vice versa.

## VeriMath and authoring

- One canonical mathematical `Value` DAG represents scalars, tensors, indices, Boolean predicates, constants, arithmetic, selection, calls and explicit conversions. A value identifies a node **and output** in its owning function. A finite domain gives coordinates; an index map transforms them. Prove domain membership, injectivity, coverage and disjointness where needed. Integer reasoning must justify every conversion to bounded machine arithmetic.
- Functions compose without copying their bodies. Bind arguments in typed environments; instantiate only what a consumer needs. A common finite recurrence supports reductions, folds and scans without erasing empty-domain behavior, order, intermediate outputs or the preconditions for reordering. Prove initialization, preservation and exit; a loop annotation does not prove progress.
- The ordinary Rust math API and `#[function]` project one typed interface from the definition. Do not build a second signature language, a Rust source interpreter or a string-based binding protocol. `op.ports()` selects interface positions; `op.math()` references approved values without rerunning the definition. An exposed intermediate is a value, not an extra anchor namespace. Old and new state can be distinct values and ports sharing one storage object and ABI binding.
- There is one exact mathematical interpretation. Ghost analysis establishes existence, identities and domain conditions; finite executable arithmetic supplies sound bounds and rounding. Affine, polynomial, interval and error representations are derived views tied to specific values, not competing semantics. Normalization must preserve definedness and the interpretation relevant to the policy. No unproved analytic law or host floating result is an oracle.
- Build and freeze in the author environment. The verification service never runs submitted Rust. The theorem starts at independently approved canonical objects, not source spelling or macro expansion. A claim about source equivalence needs a separate justification.

Keep identities distinct. A `Value<D, R>` denotes a mathematical value of element kind `D` and rank `R`, including rank-zero scalars. A `Port` identifies a position in a frozen interface, `Storage` a physical object, and `ParamId` an ordinal in the actual ABI. Connect them by typed projections and explicit bindings, not repeated string keys. Preserve equal-width format distinctions. Names can label diagnostics or supply external symbols; they are not semantic join keys.

The math module owns its values. A kernel builder borrows the approved interface and owns its physical definitions and optional hint-local values. Handles identify their owner without holding an exclusive borrow across the next instruction. At freeze, retain only scoped identities and owned data, not Rust addresses. Do not introduce a separate physical expression tree to combine observations with math.

## Typed PTX and hints

The DSL stays close to hardware, not a tile compiler. Preserve the union of existing authoring and formal instruction capabilities, including actual scheduling freedom. Distinguish **constructible**, **emittable** and **verifiable**. Unsupported verification cannot authorize an otherwise emittable instruction. Do not strengthen unqualified `add.f32`, `sub.f32` or `mul.f32` to separately rounded `.rn` operations.

Use typed Rust/Verus data and exhaustive consumers: one instruction shape, one target-specific legality and outcome model, one operational meaning and one canonical encoding specification. An abstract transfer must justify its relation to the concrete step. No second text backend or opcode registry. A derived flat execution view or def-use index is not another source program.

`Reg` is a mutable location; `Def` identifies a particular result at a static site. A dynamic observation combines that definition with the relevant execution instance (call, rank, thread, loop iteration, branch or event generation) and projection. A bare register cannot identify a past value. Views organize physical positions; prove fragment layout, coordinate correspondence and joint participation before reading a collective as a mathematical tile. `ideal`, `decoded` and `bits` are different projections into the same math language. Reject foreign, stale and ill-scoped handles, including at frozen input boundaries.

The intended author vocabulary is small. These lines illustrate intent, not current Rust signatures:

```text
k.hint(acc.tile()).represents(math.dot.prefix(done))
k.hint(load).reads_from(producer.write(iteration))
h.track(h.head(acc).decoded() - y * h.head(mass).decoded())
```

Hints preserve expensive-to-rediscover intent next to the code. They may come from authors or helpers. Do not require a duplicate commentary, sidecar proof, automatic hint discovery, kernel recognizers or combinatorial hint search. Diagnose incorrect references and unproved suggestions locally. Measure the cost saved, not the number of accepted hints.

**Erasure test:** deleting `H` may change proof work, diagnostics or completeness under a budget, never `S/P/L`, their semantics, or canonical PTX. If removing an annotation changes the ideal operation, it is a component boundary in `P` requiring independent authorization in `S` and a refinement proof. For example, `1-d+d²` for `d=x-1` is not `1/x` because a hint says so. A permitted approximate realization still owes its range, effects, functional relation and numerical bound. There is no global approximate-kernel bypass.

## Checker and representation

- Use the same runtime data in ordinary Rust and Verus. `spec` interprets the data, `exec` performs finite work, `proof` establishes the connection. No feature-dependent implementation, shadow AST or alternate trusted decoder. Freeze owned tables with scoped typed IDs and checked capacities, references, bounds and well-formedness. Verify round trips on the supported domain and canonical re-encoding of accepted bytes. Reject ambiguity, wrong versions and trailing data.
- Derive obligations from `S/P/L`. Interleave structural execution, induction and refinement as needed. Derive scoped facts from checked postconditions, not from membership in a global fact store. A reusable summary is conditional on the actual component, bindings, scope, observations, assumptions and effects. A Rust helper name confers no authority. No public proof IR, global proof scheduler or per-kernel pass pipeline.
- Use deterministic traversal, finite work accounting, indexed access and local caches. Retain correlations needed at boundaries; justify weakening. Preserve a stronger independent bound even when a weaker hint is true. Keep the baseline path and its work allowance available if a suggested decomposition fails downstream. Do not enumerate hint subsets. No online SMT; Verus/Z3 verifies the general algorithms offline.
- For concurrent pipelines, track the actual producer generation, participating threads, outstanding readers and completion events. Prove safety for every permitted prefix and a common final observation. Do not assume coherence to prove the absence of conflicts that would justify it. Cross-device transport assumptions must be explicit.

### How a relation is consumed

Start at a required observable, not an instruction pattern. Map the observable to its actual producer and dynamic domain. Apply the relevant relation in the current scope, projecting the original operands and effects. Discharge its premises at those same instances; propagate the proven result only to the scope where it holds. At a branch merge cover each reachable predecessor. At a loop head replace the unbounded history with an inductive relation. Keep the site and the unsolved condition if a premise cannot be discharged. A plan can choose an order or suggest a lemma; it cannot manufacture a fact or omit an obligation.

For example, online softmax can maintain a running maximum, mass and accumulator. Prove a partition of the legal keys and the exact rescaling identity before reasoning about rounding. For output `y`, bounding the correlated residual `decoded(acc) - y * decoded(mass)` can be tighter than dividing unrelated intervals. Prove positivity before division, account for the final reciprocal and output rounding, and distinguish the F32 denominator path from any BF16 conversion on the PV path. Initial empty tiles, masked entries and shared-buffer reuse require their own evidence. The residual is a useful `track` suggestion, not an attention-specific checker primitive.

## Target packages and trust boundary

The first five rows are independent Verus roots in gate order. A dependency build does not verify a root. The table assigns responsibilities, not implementation status: see the [checkout map](../verikernel/README.md#crates-and-tools) before using a package or API. Add a package only with a real consumer.

| Path | Cargo package | Responsibility and allowed direction |
|---|---|---|
| `verimath/model` | `verimath-model` | Declarative math data and semantics; no kernel, hardware or checker dependency |
| `verimath/check` | `verimath-check` | Verified finite math algorithms over the math model |
| `verikernel/model` | `verikernel-model` | Declarative program, launch, hardware profiles, execution and satisfaction over the math model; no hints, format or checker |
| `verikernel/format` | `verikernel-format` | Verified frozen representation, lowering and canonical encoding over the models; no verdict |
| `verikernel/check` | `verikernel-check` | Verified kernel checker over the models, math checker and format; no authoring, simulator or CLI |
| `verimath/api` | `verimath` | Math author API over the math model and macros, not the math checker |
| `verimath/macros` | `verimath-macros` | Project typed function interfaces, never authorize semantics |
| `verikernel/dsl` | `verikernel` | Typed PTX author API over VeriMath, physical data and format; no checker |
| `verikernel/cli` | `verikernel-cli` | Offline I/O, diagnostics, assembly and artifact management; no alternate verifier |
| `tools/ptx-sim` | `verikernel-sim` | Independent CPU diagnostics and experiments; no checker or authority to issue results |

VeriMath has no PTX, CUDA, VeriKernel or VeriEngine dependency. No verified root depends on authors, simulation or publishing. The two model roots remain declarative. Keep exact dependency/feature allowlists and test both intended and forbidden edges.

## Offline integration

VeriGraph extracts kernel contracts from the model function, including live values at cuts, state transitions and error allocations. It checks the final graph's bindings, dispatch coverage and composed relations independently. Two valid kernels with swapped residual inputs can implement a wrong graph. Re-establish the identity and proof of any imported summary; never accept an author-supplied success bit.

Only a bound checked result authorizes production emission. Bind the approved spec, program, launch, target profile, checker revision, canonical PTX bytes, assembler and flags, cubin digest, entry, ABI and resources to the delivered artifact. Recheck affected claims on changes. VeriEngine consumes approved offline artifacts and plans, not a runtime proof system. Reviewers still trust the intended specification, physical model, formal toolchain, compiler correspondence and actual delivery path. Hashes identify bytes; they do not prove correctness. Assembly, driver behavior and silicon conformance remain outside the formal theorem.
