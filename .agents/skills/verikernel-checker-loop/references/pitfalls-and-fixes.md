# Checker Loop Pitfalls & Permanent Fixes

Empirical failure modes encountered during VeriKernel checker development and their mechanical remedies.

## 1. Hidden Model-Dimension Hardcoding Surviving Unit Tests
- **Symptom**: Checker slice passes all unit tests and `just check verikernel`, but a blind trial fails with `Inconclusive(Preparation(SymbolicDomain(Unsupported)))` on an unseen width (e.g., `3072` instead of `4096`) or warp count (e.g., `32x3` instead of `32x4`).
- **Root Cause**: Proof geometry/reference modules hardcoded concrete model dimensions (`4096`, `12288`, `151936`, `grid[0] == 128`, `block == [32, 4, 1]`) instead of symbolic `width = 32 * gx` and `block = [32, bh, 1]`.
- **Permanent Rule**: Run [audit_slice.sh](../scripts/audit_slice.sh) during patrol to flag width-literal `WARN`s in `verikernel/check/src/`, and always validate every mechanism with a **Frozen-Checker Blind Trial** on unseen non-power-of-two widths and warp counts.

## 2. Proof Certificate Disconnected from Packager or Consumer
- **Symptom**: Checker verifies a group or step theorem (`CheckedExchange`, `CheckedStep`), yet a real downstream model package cannot certify or package end-to-end (e.g., `verikernel-cli` lacks `package_checked_exchange`, `step_cert` rejects `Storage::Bf16` paged slots, or `step_graph` rejects `StepBuilder::peer_table` and falls back to built-in collectives).
- **Root Cause**: Unit tests invoked `ptxas` + `build_candidate` directly on emitted bytes instead of routing through the certified packager, or tested only an F32 synthetic fixture.
- **Permanent Rule**: Every checker certificate type must have a certified `verikernel-cli` packager entrypoint and an end-to-end consumer test exercising actual target dtypes (`Bf16` and `F32`). Never bypass certified packagers or hack around contract gaps downstream (`AGENTS.md` §5.1).

## 3. Cross-Module Z3 Trigger Pollution & Long-Tail `rlimit` Stalls
- **Symptom**: An untouched proof in another module starts timing out after adding a new checker submodule, or a single proof function stalls for `>10 min` under Z3.
- **Root Cause**: Unscoped `open spec fn` quantifiers leak triggers into the crate-wide SMT context, or large monolithic `proof fn`s exceed solver budget.
- **Permanent Rule**:
  1. Never let Agy interactively brute-force triggers. Delegate to Codex with `cargo verus focus ... -- --log smt --log call-graph` to pinpoint the polluting trigger or slow quantifier.
  2. Keep files `<= 300` LOC, `<= 12` `proof fn`s/file, `<= 6` params/`proof fn`; use `hide(...)` / `opaque` spec boundaries and focused helper lemmas.
  3. On genuine long-tail obligations, use bounded function-level `#[verifier::rlimit(N <= 100)]` rather than burning hours chasing minimal rlimits (verification budget is mean `< 1 min`, max `< 10 min`; never use global `--rlimit`).

## 4. Inner-Loop Full-CI Thrashing
- **Symptom**: Codex spends 5–10 minutes per tiny proof edit waiting for all five Verus roots to re-verify.
- **Root Cause**: Invoking `just check verikernel` inside iterative proof edits.
- **Permanent Rule**: Inner iterations must run module-scoped focus:
  ```bash
  ./script/verify exec bash -lc 'just --justfile verikernel/Justfile focus verikernel-check <submod>'
  ```
  and targeted CLI tests (`cargo test --offline --locked -p verikernel-cli --tests --release -- <filter>`). Reserve full `just check verikernel` for final slice verification and stacked integration.

## 5. Read-Only `.git` Inside `./script/verify exec`
- **Symptom**: `git add` / `git commit` / `git cherry-pick` fails with `Read-only file system` when invoked inside `./script/verify exec`.
- **Root Cause**: The container wrapper intentionally mounts the shared `.git` object store read-only.
- **Permanent Rule**: Execute all `git` operations directly on the **host shell**; execute only Verus, `verusfmt`, Cargo, `ast-grep`, and `just` commands inside `./script/verify exec`.

## 6. `audit-tcb.sh` Rejecting New Top-Level CLI Test Files
- **Symptom**: `just check verikernel` fails at `./scripts/audit-tcb.sh` with `unexpected Cargo target ('test', '<suite>', '.../verikernel/cli/tests/<suite>.rs')`.
- **Root Cause**: `verikernel/scripts/audit-tcb.sh` allowlists only `tests/package.rs` for `verikernel-cli`.
- **Permanent Rule**: Never modify `audit-tcb.sh` to add test targets. Mount every new CLI test suite as `verikernel/cli/tests/<suite>/mod.rs` (removing crate-root `#![...]` attributes and unwrapping any outer `mod <suite> { ... }` block) and register `mod <suite>;` in `verikernel/cli/tests/package.rs`.

## 7. Syntactic AST-Template Fragility & Per-Operator Family Proliferation
- **Symptom**: An algebraically equivalent, zero-spill optimized PTX schedule (e.g., hoisting page-table translation to an outer page loop with `step = 2` paired-key unrolling + guarded odd tail, or fusing an elementwise prologue/epilogue) fails with `Inconclusive`, or supporting fused operators causes combinatorial growth in checker modules.
- **Root Cause**: The recognizer matched a rigid instruction sequence or named operator AST instead of normalizing affine addressing (`sym_int`/`linear`), hoisted loop invariants, unroll factors, and pluggable scalar DAGs around an orthogonal concurrency skeleton.
- **Permanent Rule**: Restrict top-level recognizers to the five orthogonal concurrency skeletons with pluggable scalar prologue/epilogue DAGs and semantic address/loop normalization; test invariance to equivalent instruction orderings, hoisted invariants, unrolls, and epilogue fusions in Phase-5 blind trials.

## 8. Degrading SOTA Kernels or Escaping into `0%-Certified` DSL Wrapper Fallbacks
- **Symptom**: Faced with `Inconclusive`, an agent either slows down a fast kernel schedule to fit a narrow checker template or routes blocks through `build_unverified` / `Inconclusive` `gap_fallback` while downstream CLI gates still report `PASS` (`0 / N` certified calls).
- **Root Cause**: Treating `Inconclusive` or unverified PTX packaging as an acceptable delivery state rather than an upstream mechanism-checker gap, or running a lightweight `flash` orchestrator that overrides `FAIL` pre-freeze reviews and deletes frozen `.spec` baselines.
- **Permanent Rule**: Never degrade SOTA kernel schedules to fit an under-parameterized checker, never use `build_unverified` or `0%-certified` gap fallbacks as production delivery, never run a `flash`-tier top-level orchestrator, and hard-block freeze and merge on any concrete Reviewer `FAIL`.
