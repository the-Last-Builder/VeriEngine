# VeriKernel execution and acceptance

Start with the [approved contract](verikernel.md). This plan specifies **what to establish**, not what has passed. For commands and interfaces actually present at your assigned revision, consult the [development guide](../verikernel/docs/development.md), [architecture](../verikernel/docs/architecture.md), [audits](../verikernel/docs/tcb-and-audit.md) and that revision's manifests. No step below grants permission to change a release, use a GPU or weaken a gate.

## Before taking a task

1. Obtain the exact base commit and tree, scope, owner, inputs, expected consumer, theorem or behavior, positive cases, counterexamples, prohibited changes, checks and reviewer. A task is a capability with a consumer, not a directory to fill. Read the applicable contract sections even if the assigned historical checkout predates them. The orchestrator must supply those sections with the task when absent.
2. Distinguish **delivered**, **candidate only** and **target**. Record the evidence for each capability separately: theorem and premises, ordinary API, assembly, simulation, hardware run or measurement. Never promote one kind of evidence into another. A clean compile is not verification. Neither a proof count nor a historical benchmark measures coverage.
3. The orchestrator owns public contracts, dependency changes, scope, acceptance and release. A writer owns one isolated worktree and one bounded change. Assign one integration owner for shared files. A separate reviewer checks the exact candidate, especially semantic weakening, vacuity, missing consumers and lost negative controls. Kernel authors in acceptance trials cannot edit the checker or the approved specification.
4. Preserve unexpected changes and failed candidates. Reconcile live refs, worktree, index and ownership with receipts before continuing. Do not replay prior imports, rewrite history, discard changes, clean other worktrees or push. Keep build outputs isolated. Use pinned containers, not host verification tools. Explicit approval and lab scheduling are required before GPU work.

The orchestrator may replace APIs, crate organization, algorithms and CI within the approved scope. Implementers must not independently change mathematical meaning, satisfaction, hardware assumptions, verdicts, audit exceptions, canonical interfaces or release thresholds. Escalate changes of goal, new trust assumptions, external costs or publication, irreversible operations on user assets and explicitly reserved permissions to the project owner. A design approval is not an authorization to perform those operations.

Use one status per exact task. `Ready` requires inputs and permission. `Working` has one writer. `Review` freezes the candidate. `Verified` requires the scoped checks and independent acceptance. `Integrated` requires the combined gate. `Delivered` requires release acceptance. `Blocked` records the failure, evidence and next permitted action; resolve the cause before returning to `Ready`. A worker returning is not acceptance, and delivering a slice does not complete the project.

For a resource failure, compare fixed reference and candidate sources, toolchain, budget and solver profiles. Identify expensive unfolding or quantifier instantiation before proposing a proof change. Do not retry until green. Distinguish this from an actual counterexample, an unsupported instruction, a rejected hint and a conservative numerical bound: each has a different remedy.

## Migration sequence

Close the outstanding historical integration under its **original** rules first. Preserve the failure and compare it against the last passing reference under fixed resources. A diagnostic profile is not a proof. Honor any separate approval required for a proof-only repair. Keep the delivered line stable; start one migration integration line from the accepted baseline. Integrate small, independently reviewable capabilities, not a batch of long-lived divergent implementations.

| Decision point | Evidence needed before advancing |
|---|---|
| Baseline | Inventory current mathematical and execution theorems, the separately accepted grid assets, existing DSL/IR expressivity, target-specific schedules, simulation, resource and negative controls. Classify pending work explicitly. |
| Mathematical feasibility | Test native real completeness without extra assumptions before constructing a completion. Establish existence, uniqueness, usable finite enclosures and rounding for `1/sqrt(128)` to F32 `0x3db504f3`. Prove positivity, tail bounds and `exp(x-y) * exp(y) = exp(x)`, and round `1/ln(2)` to F32 `0x3fb8aa3b`. Resolve this risk before bulk analytic migration; do not build a general analysis library first. |
| Author feasibility | Compile a real typed function, bind frozen ports and math, call a Rust helper, retain a definition across register reuse and reject a foreign handle. Check ordinary Cargo construction and CPU execution without local Verus, Z3 or CUDA installations. Pin portable Rust support libraries; erasing ghost code alone does not remove absolute path dependencies. |
| Canonical objects | Establish actual consumers for each new root. Move ownership separately from semantic changes where possible. Compare old and new definedness, ranges, magnitude, bit policies, effects and observations on shared fragments. Prove semantic preservation where expressible. Check malformed input and canonical round trips. |
| Authoring and encoding | Migrate existing instructions, control, layout, target and schedule choices. Compare actual instruction order, qualifiers, ABI, resources and canonical bytes. Preserve the existing simulator, assembly checks and independent diagnostic paths without adding them to the trusted checker. |
| First generic result | Freeze, read, verify and emit through one real public path. Accept direct and indexed F32 transport, multiple independent outputs and a scalar FMA on both targets. Vary names, registers, reuse and legal order. Require general soundness plus non-vacuous executable successes, checked violations and explicit unsupported cases. No fixed program recognizer. |
| Grid and recurrence | Compose the vector reference on a common final image before promoting the single satisfaction predicate. Prove equivalence at unit geometry and all admissible schedules at larger geometry. Then handle guarded arithmetic, loops and reductions, including zero trips and non-divisible tails. |
| Collective execution | Start with shuffle, shared transfer, barrier and a single MMA. Then establish async completion, producer/consumer handoff, multiple generations and WGMMA. Check actual launch participation, fragment coordinates, visibility, progress and safe reuse at each step. |
| Refinement and release | Combine verified integer, partition, algebraic, rounding and error algorithms with the actual execution. Close GEMM, attention and device communication against independent math, then apply the production gates below. |

Once the math model is stable, math checking and physical modeling can proceed independently. Format needs the models; kernel checking needs both lines. Start numerical work early and consume it in the smallest real kernel available. Retain physical authoring support for `sm_90`, `sm_90a` and `sm_120a`. Do not expand the general async or Tensor Core checker before the first executable scalar result. A feasibility failure changes the implementation plan, not the acceptance criteria.

## Regression requirements

- **Math and effects:** empty domain, undefined formula, dangerous conversion direction, missing policy, insufficient precision, `-0` versus `+0`, packed lanes sharing protected bytes, undeclared writes, missing writes, and same-value writes to protected state. Preserve the [existing controls](../verikernel/docs/opspec-semantics.md#machine-checked-examples-and-counterexamples).
- **Scalar:** indexed copy at index one can match both local access sites and return out of bounds. For `x + 2^-24`, replacing the FMA addend by zero meets the loose physical budget but violates the ideal formula. At `x=1`, tightening only the budget to `2^-25` rejects the correct formula's rounded result. Preserve the [whole-kernel examples](../verikernel/docs/architecture.md#single-thread-satisfaction-subset), not just initialized-register fragments.
- **Grid:** two blocks of 33 threads with stride 32 collide and omit index 65. Prove no wrap and no duplicate or missing coordinates. A tile width of 16 at `K=17` needs a guarded tail. Handle zero length according to the contract, not by silently filtering it out. Include overwritten induction variables, zero step, wrapping increments, uninitialized reads, faulting stores and incomplete service prefixes.
- **Concurrency:** equal PCs do not establish participation. Reject missing waits, stale producers, outstanding readers, early reuse and deadlocks under admissible schedules. Exercise a two-slot ring beyond four iterations to revisit the same slot and parity in another generation. Validate a real prologue, steady state and drain.
- **GEMM:** prove every K term exactly once and the correct pairing and output mapping under legal reordering. Exercise omitted and repeated tiles, swapped B fragments and accumulators. Preserve [existing experiments](../tools/ptx-sim/tests/gemm.rs).
- **Causal GQA:** prove the full allowed key set, QK coordinates, mask, scale, common weights and V pairing, positive denominator and error in actual numerator and denominator precisions. Check finite mask sentinels, multiple KV heads and reused shared memory. Preserve [missing QK, skipped KV, swapped PV and missing diagonal mask cases](../tools/ptx-sim/tests/attention.rs). With zero Q/K, first V `0.5` and 63 following zeros, row zero must be `0.5`, not `0.0078125` under a `0.05` budget.
- **Hints:** compare absent, helpful, wrong, stale, foreign, duplicated, inconsistent, oversized and locally true but weaker suggestions. Keep `S/P/L` and emitted bytes identical. Check a suggested decomposition that fails only downstream. Measure work and elapsed time including hint handling. A known bad kernel never passes; require `Fail` only with a checked witness.
- **Independent specification:** hold the kernel fixed. Enlarge the input domain, tighten an error requirement, demand exact bits, add a protected region, expose another live output or change the legal launch range. Require the checker to account for the changed obligation even if the physical implementation has not changed.
- **Coverage limits:** two 64-key tiles at sequence length 128 do not exercise generation wraparound in a two-slot pipeline. Use longer inputs to force reuse, and verify that the correct Q data remains available when shared storage is repurposed. Do not extrapolate a fully unrolled single-block result to a looped grid.

## Integration and release

Use the repository's ordered gates for acceptance of an integrated candidate, not for each worker's local iteration. Run from the repository root in a clean, authorized candidate worktree:

```bash
just audit verikernel
just check verikernel
just check workspace
./script/verify exec cargo check --workspace --offline --locked
just audit api
```

The [current recipe](../verikernel/Justfile) and [audit](../verikernel/scripts/audit-tcb.sh) pin the existing roots, packages, links and negative controls. Change manifests, lockfile, per-root checks, target/feature/dependency allowlists, physical source coverage, private proof suite reachability, [audit mutations](../verikernel/rule-tests/audit-negative.sh), API generators and consumers in the same structural change. Never temporarily exempt a directory or accept either architecture indiscriminately. Verify every admitted root independently with `--locked --offline --fwd-verus-args-to roots` and `-V spinoff-all --no-cheating`. A focused proof, cached log or dependency build cannot replace that gate.

Preserve proof and lint redlines. Do not add axioms, unchecked implementations, caller preconditions, conditional alternate algorithms, assumptions, admissions or resource increases to obtain acceptance. Reproduce the intended rejection reason for missing roots, hidden sources, unauthorized features and proof escapes. Regenerate compiler-derived references with `just audit sync-api` when their source interfaces change; do not hand-edit generated headers.

Keep a receipt per exact candidate: base and resulting commit/tree, changed scope, command, toolchain, exit code, logs and digests, gate coverage, omissions, reviewer findings and accepted premises. A changed merge result needs new evidence. Review the **entire** candidate against the delivered base before authorizing a clean fast-forward. Local review, combined verification and delivery are separate transitions.

Remove superseded interfaces only once consumers, capabilities, proofs, examples and controls have migrated. Remove the old parser as a production route, text emitter, row-based hint protocol and temporary adapters; do not leave two authorities or a compatibility switch. Keep the useful mathematics, not kernel-specific recognizers.

## Production acceptance

- Freeze `S`, the target profiles and checker. An independent author must implement a new legal schedule using only the public DSL, ordinary helpers and optional readable hints. Exercise looped BF16 GEMM and causal GQA on Hopper and Blackwell. Vary budgets, protected outputs and input domains independently of implementations. Changing the original spec to fit the kernel is a failure.
- Freeze the corpus and host before timing. On the exact final programs, report total static verification **mean < 1 minute, maximum < 10 minutes** with coverage and counts of pass, fail, inconclusive, unsupported and invalid inputs. Identify unsupported cases within the unresolved population, not as extra successes. Separate preparation, checking/replay, assembly and end-to-end time. Target milliseconds for ready evidence, no online SMT. Report the separate 10–30 minute complex first-build budget without folding it into replay or hiding work.
- Assemble and benchmark the same bound artifact per target. Require zero register spills and zero observed violations of static numerical bounds. Reach **at least 95%** of the corresponding cuBLASLt and FlashAttention-3 baselines on each architecture and of the corresponding NCCL / DeepEP baselines for AllReduce, All-to-All and fused compute/communication on 8×H20. Simulation, compiled runners, other baselines and old hardware reports do not qualify.
- Recheck the exact graph call bindings, state, dispatch and artifact identity offline. A kernel result does not authorize a graph. Keep the runtime free of proof dependencies.

## Documentation ownership

Update the affected checkout documentation, generated references, templates and agent skills with the change that moves a public path or guarantee. Keep the [design](verikernel.md) about approved invariants; name unimplemented targets as such. Only an explicit decision changes the goal. Preserve historical observations as dated evidence, not active instructions. Never paste a branch snapshot or a session log into the product contract.

The orchestrator keeps one local execution checkpoint with the contract revision, delivered reference, accepted integration base, candidate, assigned owners and worktrees, dependency commits, blockers, evidence and next authorized action. Local reports are not part of a Git clone. If missing, recover the contract here and establish actual status from the assigned tree and verifiable receipts. Treat unavailable evidence as unknown, not as success or authorization to rerun old work.

At each handoff record what changed for consumers, unresolved assumptions, checks run and omitted, and the earliest unblocked action. Revisit the design if new schedules routinely demand checker edits, helpers duplicate instruction semantics, hints become proof scripts, the test domain shrinks, or proofs lack consumers. Completion requires the architecture, soundness results, independent authoring challenge, production acceptance and maintainable gates together.
