---
name: verikernel-checker-loop
description: >-
  Use when implementing, extending, generalizing, auditing, integrating, or
  blind-testing verikernel-check, verimath-check, or verikernel-cli certified
  packagers and step bindings with Antigravity (Agy) and Codex CLI. Enforces
  frozen TCB isolation, orthogonal composable mechanism checkers, zero SOTA
  performance compromise, proof modularity, non-fast Codex delegation,
  diff-level patrol, and frozen-checker blind trials.
---

# VeriKernel Checker Development Loop (Agy + Codex CLI)

Operational runbook for driving `verimath-check`, `verikernel-check`, and `verikernel-cli` (certified packagers and `StepGraph` exporters) with **Antigravity (Agy)** as orchestrator and **Codex CLI** as Verus prover and stacked integrator. Read [verikernel/SKILL.md](../../../verikernel/.agents/skills/verikernel/SKILL.md) and [verikernel-execution.md](../../../docs/verikernel-execution.md) for domain semantics and acceptance gates.

## 1. Orchestration Topology & Role Split

- **Default topology (no standing Swarm)**: Run a **single Agy orchestrator** driving **N file-disjoint `git worktree` Codex CLI sessions** plus a **periodic diff-level patrol cron (`3–10 min` adjustable via `schedule`)**. Do not maintain standing Swarm workers; use at most an optional one-shot read-only review immediately before final `--ff-only` landing.
- **Strict division of labor**:
  - **Agy** owns architecture, contract boundaries, disjoint worktree slicing, periodic diff audits, critical filtering of adversarial reviews, and final `--ff-only` landing onto `main`.
  - **Codex CLI** owns all Verus proof authoring, trigger/`rlimit` convergence, `>10 min` proof stalls, and stacked multi-branch cherry-pick integration. **Agy must never interactively hand-grind Verus triggers, `rlimit` budgets, Z3 timeouts, or multi-commit rebase tails.**
- **Model & quota policy**:
  - Default model is `${CODEX_MODEL:-gpt-6.3-astra}` invoked through [run_codex_nonfast.sh](./scripts/run_codex_nonfast.sh).
  - Non-fast execution (dedicated `CODEX_HOME` without `service_tier = "fast"`) is mandatory by default. Pass `--allow-fast` only with explicit user authorization or for an approved `>15 min` surgical proof deadlock.
  - Keep patrol cadence at `3 min` during active sprints and `10 min` during long verification runs or tight orchestrator quota. Never call `swarm_wait` on a turn that outputs user-visible text.
  - **Orchestrator capability floor & fail-closed review**: Never run a lightweight `flash`-tier model as the top-level orchestrator. Any independent spec/TCB or pre-freeze review returning `FAIL` with a concrete counterexample (e.g., intermediate BF16 rounding collapse vs. F32 internal accumulation, sparse write-set vs. full-buffer `InOut` obligation, or real checkpoint weight outliers outside `CoreValueRange`) mechanically blocks freeze and merge — never mark a failed review complete and never delete or overwrite frozen `.spec` files to bypass immutability guards.

## 2. Orthogonal Mechanism Architecture (Anti-Template Rules)

`verikernel/check/src/` is an untrusted, Verus-verified proof producer (zero lines in TCB) factored strictly into two layers:

- **Bottom layer — Operator-agnostic proof primitives**: `sym_int`, `linear`, `farkas`, `partition`, `partition_nd`, `swizzle`, `spans`, `access`, `concurrency`, `reduction`, `lifting`, and `advice`.
- **Top layer — Five orthogonal physical concurrency skeletons + pluggable scalar DAGs**:
  1. Affine/indirect map & sparse-frame scatter;
  2. Warp/CTA tree reduction;
  3. Pipelined Tensor-Core (`wgmma`/`mma.sync`) contraction;
  4. Online-rescaling streaming/split reduction;
  5. Peer system-barrier exchange.
- **Ban per-operator family proliferation**: Never create a dedicated checker family per ML operator name or fused pair (`rmsnorm_rope`, `gemm_swiglu`, `allreduce_rmsnorm`). Support operator fusion by composing a general scalar Prologue/Epilogue expression DAG and normalized affine/indirect addressing around one of the five concurrency skeletons.
- **Ban rigid instruction-order AST matching (Syntactic Fragility)**: Normalize affine address arithmetic (`sym_int`/`linear`), associative register accumulation, hoisted outer-loop invariants (e.g., page-table lookups hoisted per page), and multi-step unrolled loops (`step = 2/4` + guarded tail) semantically so algebraically equivalent PTX schedules do not spuriously return `Inconclusive`.

## 3. Six Non-Negotiable Checker & Proof Redlines

Enforce mechanically with [audit_slice.sh](./scripts/audit_slice.sh):

1. **Physical TCB Freeze**: `verimath/model/src`, `verikernel/model/src`, `verikernel/format/src`, `vericache/**`, and `verikernel/scripts/audit-tcb.sh` are **read-only** during checker loops (verified by directory SHA-256 and empty `git diff`). Any TCB expansion must land first as an isolated, human-readable spec commit audited by an independent adversarial Codex review (see [prompt-templates.md](./references/prompt-templates.md#4-independent-adversarial-spec-and-tcb-review)). Absorb review findings critically: discard low-ROI hypotheticals and act only on concrete soundness, vacuity, or generality witnesses.
2. **Mechanism-Family Parametricity & Zero SOTA Performance Compromise**:
   - Certify parametric mechanism families (e.g., `width = 32 * gx`, `1..=8` warps/CTA, dynamic extents, guarded non-divisible tails, unroll factors, and pluggable scalar epilogues). Never hardcode concrete model widths/tiles (`4096`, `12288`, `151936`, fixed `32x4` blocks), concrete model/operator names, or planning/milestone tags in checker code, tests, or commit messages.
   - **Generalize the checker, never degrade the kernel**: Certified verification has `0%` runtime overhead. When a faster zero-spill SOTA PTX schedule (loop unrolling, invariant hoisting, warpgroup overlap, fused epilogue) returns `Inconclusive`, **never rewrite a fast SOTA kernel into a slower schedule to fit a narrow recognizer**, and **never ship an unverified `build_unverified` or `0%-certified` `Inconclusive` wrapper fallback**. Loop back to generalize the orthogonal mechanism skeleton so the SOTA schedule certifies at full hardware speed.
3. **End-to-End Packager, Consumer & Authoring DX Closure**:
   - Every proof-carrying certificate (`CheckedKernel`, `CheckedGraph`, `CheckedExchange`, `CheckedStep`) must pass through `verikernel-cli` certified packagers (`sm_90a` + `sm_120a` `ptxas` `0B` stack / `0B` spill + SASS forbidden-instruction scan) and bind cleanly to its downstream `StepGraph` / `model-package` consumer. Tests must never bypass certified packagers with raw `ptxas`. Per `AGENTS.md` §5.1, stop and fix upstream contract gaps instead of hacking around them downstream.
   - **Dual-sided authoring DX**: Emit actionable, structured `Inconclusive` diagnostics (naming the closest candidate skeleton, failing stage, and violated shape/loop/address/error invariant rather than an opaque catch-all) and keep parametric DSL schedule builders and generated `PUBLIC_API.rs` aligned so baseline bring-up obtains `Verdict::Pass` without blind AST guessing.
4. **Readable Proof Modularity & Time Budgets**:
   - New or modified checker `.rs` files: `<= 300` LOC, `<= 12` `proof fn`s per file, `<= 6` parameters per `proof fn`. Bundle state into named ghost context structs and expose concise wrapper `proof fn`s with clear `requires`/`ensures` clauses for human readability.
   - Verification time target: **mean `< 1 min`, max `< 10 min`**. Use bounded function-level `#[verifier::rlimit(N)]` (`N <= 100`). Relax `N` moderately on long-tail obligations rather than burning hours minimizing rlimits; **never pass global `--rlimit`**.
5. **Zero Cheats**: Zero `assume`, `admit`, `external_body`, `external_fn_specification`, `external_type_specification`, `unsafe`, lint suppressions, or multicast instructions (`MULTIMEM`, `LDGMC`, `STGMC`, `REDGMC`, `ATOMGMC`) in unicast peer kernels. All five verified roots must pass `-V spinoff-all --no-cheating`.
6. **Positive + Negative Twins + Frozen Blind Trial**: Every positive dual-SM schedule requires negative twins (omitted tail guard, broken wait group, altered mask/rescale, unguarded page indirection, multicast SASS), followed by an isolated **Frozen-Checker Blind Authoring Trial** (`0` edits outside `verikernel/cli/tests/`) exercising unseen widths, warp counts, and compositions.

## 4. Five-Phase Execution Loop

### Phase 1 — Disjoint Worktree Slicing
- Freeze the base SHA on `main`. Partition parallel tracks into **100% file-disjoint write scopes** (e.g., `check/src/indexed/**` vs. `check/src/collective/**` vs. `check/src/step_cert/**`).
- Forbid parallel workers from editing shared root files (`verikernel/check/src/lib.rs`, `verikernel/cli/tests/package.rs`, `verikernel/scripts/audit-tcb.sh`). Defer shared root wiring to Phase 4.

### Phase 2 — Non-Fast Codex Slice Execution
- Launch each slice via [run_codex_nonfast.sh](./scripts/run_codex_nonfast.sh) using Template 1 in [prompt-templates.md](./references/prompt-templates.md).
- **Inner-loop CI discipline**: Iterate with module-scoped `just --justfile verikernel/Justfile focus verikernel-check <module>` and targeted `cargo test --offline --locked -p verikernel-cli --tests --release -- <filter>` inside `./script/verify exec`. Never run full 5-root `just check verikernel` in inner iterations; run it once at slice completion.
- **Host vs. container git**: Always run `git add`/`commit`/`cherry-pick` on the **host shell** because `./script/verify exec` mounts `.git` read-only.

### Phase 3 — Active Diff-Level Patrol
- On each patrol tick, run [audit_slice.sh](./scripts/audit_slice.sh) across active worktrees alongside a concise log-tail check — never rely on "process is alive" alone.
- Watch for: frozen-path diffs, `WARN` magic-width hardcoding, `>300 LOC` files, cheats, or `>10 min` single-module Z3 stalls (diagnose via `--log smt --log call-graph`; see [pitfalls-and-fixes.md](./references/pitfalls-and-fixes.md)).
- Broadcast recurring cross-worker friction immediately into subsequent prompts. Include clickable `[basename](file:///...)` links to active logs and key files in status reports.

### Phase 4 — Single-Pass Stacked Codex Integration onto `main`
- Create one integration worktree from `main` and launch a single non-fast Codex pass (Template 2 in [prompt-templates.md](./references/prompt-templates.md)) to:
  1. Cherry-pick all audited slices onto `main` in order as clean atomic commits on host git;
  2. Merge `verikernel/check/src/lib.rs` exports cleanly and format with `verusfmt`;
  3. Mount each new CLI test suite as `verikernel/cli/tests/<suite>/mod.rs` (stripping `#![...]` crate-root attrs and unwrapping any outer `mod <suite> { ... }`) + `mod <suite>;` in `verikernel/cli/tests/package.rs`, keeping `verikernel/scripts/audit-tcb.sh` **100% untouched**;
  4. Pass and log all outer gates: `just check verikernel`, `just check veriengine`, `just audit api`, and `./script/verify exec bash -lc 'cargo test --offline --locked -p verikernel-cli --tests --release'`.
- Verify receipts (and optional 1-turn read-only audit), then land directly onto local `main` with `git merge --ff-only <branch>` (do not `git push` unless explicitly requested) and remove temporary worktrees/branches.

### Phase 5 — Frozen-Checker Blind Trial & Consumer Gate
- Launch an isolated non-fast Codex session off updated `main` (Template 3 in [prompt-templates.md](./references/prompt-templates.md)) editing **only** `verikernel/cli/tests/package.rs` and `verikernel/cli/tests/<blind_suite>/**`.
- Exercise not only unseen widths and warp counts, but also **algebraically equivalent instruction reorderings, hoisted outer-loop invariants, multi-step unrolls with guarded tails, and fused scalar epilogues** to catch syntactic AST-template fragility before downstream authors hit it.
- Validate with `audit_slice.sh --blind-only`, `just audit verikernel`, and `cargo test --offline --locked -p verikernel-cli --tests --release`, then `--ff-only` merge onto `main`.
- If the blind trial or a downstream consumer exposes hardcoded dimensions, syntactic rigidity on a valid SOTA schedule, or an unbridged packager/step contract, stop immediately, preserve the minimal reproducer, and loop back to Phase 1 to fix the upstream checker or CLI cleanly.
