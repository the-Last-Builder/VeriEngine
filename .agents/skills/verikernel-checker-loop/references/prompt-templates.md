# Codex Prompt Templates for VeriKernel Checker Loops

Fill in `<ANGLE_BRACKET>` placeholders and pass each prompt file to [run_codex_nonfast.sh](../scripts/run_codex_nonfast.sh).

---

## 1. Disjoint Checker Slice (Implementation & Verus Proof)

```text
You are implementing and formally verifying <MECHANISM_DESCRIPTION> on branch `<BRANCH>` (base `<BASE_SHA>`).

STRICT ARCHITECTURAL BOUNDARIES:
1. FROZEN READ-ONLY PATHS (ZERO edits permitted):
   - `verimath/model/**`, `verikernel/model/**`, `verikernel/format/**`
   - `vericache/**`, `veriengine/**`, `verikernel/scripts/audit-tcb.sh`
   - Never read or scan `archive/**`.
2. YOUR EXCLUSIVE WRITE SCOPE (disjoint from sibling worktrees):
   - `<CHECKER_SUBDIR>/**`
   - `<CLI_OR_TEST_SUBDIR>/**`
   - Do NOT edit shared root files (`verikernel/check/src/lib.rs`, `verikernel/cli/tests/package.rs`, `verikernel/scripts/**`) unless explicitly listed above.
3. PARAMETRICITY, ORTHOGONAL MECHANISMS & PROOF HYGIENE:
   - Certify the general mechanism family (parametric widths, warp counts, dynamic extents, guarded non-divisible tails) — NEVER hardcode concrete model widths/tiles (`4096`, `12288`, `151936`, fixed `32x4` blocks) or concrete model/operator names or planning/milestone tags.
   - **Orthogonal mechanism composition over AST templates**: Factor proof obligations through general primitives (`sym_int`, `linear`, `partition*`, `swizzle`, `concurrency`, `reduction`, `lifting`) and support pluggable scalar prologue/epilogue DAGs, hoisted loop-invariant addressing, and unrolled step sizes + guarded tails — do NOT match rigid single-order PTX AST sequences or add one-off per-operator families.
   - **Zero SOTA compromise & actionable diagnostics**: Never weaken or slow down a target SOTA schedule to fit a restrictive recognizer, and never escape to unverified `build_unverified` or `0%-certified` wrapper fallbacks; emit specific `Pending`/`Inconclusive` reasons identifying the candidate skeleton, failing stage, and violated invariant.
   - New/edited `.rs` files `<= 300` LOC, `<= 12` `proof fn`s/file, `<= 6` params per `proof fn` (pack state into named ghost structs and write clear wrapper `requires`/`ensures` lemmas).
   - Bounded function-level `#[verifier::rlimit(N <= 100)]` (relax moderately on tail obligations rather than deadlocking), ZERO global `--rlimit`, ZERO `assume`/`admit`/`external_body`/`unsafe`, ZERO multicast instructions (`MULTIMEM`/`LDGMC`/`STGMC`/`REDGMC`/`ATOMGMC`) in unicast peer kernels.
4. CONTAINER & GIT RULES:
   - Run all `git` commands on the **host shell** (the container mounts `.git` read-only).
   - Run Verus/Cargo/just inside the pinned container env:
     `VERIENGINE_ONLINE=0 VERIENGINE_CARGO_CACHE=/data/nvme2/lvjf/workspace8/.cache/cargo VERIENGINE_MODELS_ROOT=/nonexistent VERIENGINE_EXTRA_PODMAN_ARGS='--env=CARGO_BUILD_JOBS=8'`
   - Inner-loop iterations MUST use module-scoped focus:
     `./script/verify exec bash -lc 'just --justfile verikernel/Justfile focus verikernel-check <MODULE_PATH>'`
     and targeted tests (`cargo test --offline --locked -p verikernel-cli --tests --release -- <FILTER>`).

TECHNICAL GOALS:
- <GOAL_1_MECHANISM_AND_PARAMETRIC_DOMAIN>
- <GOAL_2_END_TO_END_PACKAGER_AND_CONSUMER_CLOSURE>
- <GOAL_3_DUAL_SM_POSITIVE_AND_NEGATIVE_TWINS> (`sm_90a` + `sm_120a`, `0B` stack frame, `0B` spill, negative twins refusing omitted guards, bad sync, bad bounds, or forbidden SASS).

FINAL GATES & CLEAN COMMIT (REQUIRED):
1. Run `verusfmt` on all edited/added Verus files and `cargo fmt -p verikernel-cli` on ordinary Rust CLI/test files.
2. Run and pass:
   - `just check verikernel` (all 5 roots `--no-cheating`, untouched `audit-tcb.sh`, `audit-negative.sh`, `ast-grep 11/11`, Clippy `-D warnings`, unit/doc tests)
   - `./script/verify exec bash -lc 'cargo test --offline --locked -p verikernel-cli --tests --release -- <FILTER>'`
3. Verify `git diff --name-only <BASE_SHA>..HEAD` stays strictly inside your write scope and `git status --porcelain` is empty after committing on `<BRANCH>` with a concise domain-named commit message.
4. Report: final commit SHA, 5-root Verus verified counts, dual-SM register/0B-spill receipts, and negative twin counts.
```

---

## 2. Stacked Multi-Slice Integration onto `main`

```text
You are performing a single-pass stacked integration of independently verified checker slices onto branch `<RELEASE_BRANCH>` directly above `main` (`<MAIN_SHA>`).

HOST VS CONTAINER & FROZEN BOUNDARIES:
- Run all `git` commands (`cherry-pick`, `add`, `commit`, `diff`) on the host shell.
- Run all Verus/Cargo/just commands with:
  `VERIENGINE_ONLINE=0 VERIENGINE_CARGO_CACHE=/data/nvme2/lvjf/workspace8/.cache/cargo VERIENGINE_MODELS_ROOT=/nonexistent VERIENGINE_EXTRA_PODMAN_ARGS='--env=CARGO_BUILD_JOBS=8'`
- ZERO edits to `verimath/model/**`, `verikernel/model/**`, `verikernel/format/**`, `vericache/**`, or `verikernel/scripts/audit-tcb.sh`.

EXACT STEPS:
1. Cherry-pick the slices in order as atomic commits above `<MAIN_SHA>`:
   - `<COMMIT_1>` (<SLICE_1>)
   - `<COMMIT_2>` (<SLICE_2>)
   - ...
2. Resolve `verikernel/check/src/lib.rs` `pub mod` exports cleanly and format with `verusfmt`.
3. For any slice that added a top-level `verikernel/cli/tests/<suite>.rs`, mount it under `verikernel/cli/tests/package.rs` so `verikernel/scripts/audit-tcb.sh` stays 100% untouched:
   - Move `verikernel/cli/tests/<suite>.rs` -> `verikernel/cli/tests/<suite>/mod.rs`;
   - Strip inner crate-root `#![forbid(...)]` and `#![deny(...)]` attributes (already at the top of `package.rs`);
   - Unwrap any outer `mod <suite> { ... }` wrapper so child `mod ...;` items live at the top level of `tests/<suite>/mod.rs`;
   - Add `mod <suite>;` alphabetically to `verikernel/cli/tests/package.rs` and run `cargo fmt -p verikernel-cli -- --check`.
4. Run and save full logs under `<LOG_DIR>/` for:
   - `just check verikernel`
   - `just check veriengine`
   - `just audit api`
   - `./script/verify exec bash -lc 'cargo test --offline --locked -p verikernel-cli --tests --release'`
5. Verify clean `git status --porcelain`, frozen TCB SHA-256 parity with `<MAIN_SHA>`, and summarize commit SHAs, 5-root verified counts, and all gate verdicts.
```

---

## 3. Frozen-Checker Blind Authoring Trial

```text
You are executing a FROZEN-CHECKER BLIND AUTHORING TRIAL on branch `<BLIND_BRANCH>` based on `main` (`<MAIN_SHA>`).

STRICT FROZEN BOUNDARY:
- You MUST NOT edit ANY file outside `verikernel/cli/tests/` (only `verikernel/cli/tests/package.rs` and `verikernel/cli/tests/<blind_suite>/**`).
- ZERO edits to `verimath/**`, `verikernel/{model,format,check,dsl,scripts}/**`, `verikernel/cli/src/**`, `vericache/**`, `veriengine/**`, or `templates/**`.

GOAL:
- Author strictly unseen positive schedules + negative twins across `<TARGET_FAMILIES>` using strictly unseen widths, warp counts, non-divisible tails, slice lengths, and multi-stage compositions (not duplicates of existing unit tests).
- Include **equivalent PTX instruction reorderings, hoisted outer-loop address computations, unrolled inner steps with guarded odd tails, and fused scalar epilogue variations** to stress-test semantic normalization vs. syntactic AST fragility.
- Certify all positive schedules through the frozen public verifier (`Verdict::Pass` / `CheckedGraph` / `CheckedExchange` / `CheckedStep`) and package via official `verikernel-cli` certified packagers on BOTH `sm_90a` and `sm_120a` asserting `0B` stack, `0B` spill, and `0` forbidden SASS.
- STOP CONDITION: If any well-formed unseen or algebraically equivalent schedule returns `Inconclusive`/`Unsupported` because the frozen checker hardcoded a width, tile, rigid instruction order, or contract assumption, DO NOT narrow or slow down your schedule to fit the checker and DO NOT edit `verikernel/check`. Preserve a minimal failing reproducer commit on `<BLIND_BRANCH>`, cite the exact checker lines, and stop immediately.

VERIFICATION & COMMIT (when all blind cases pass):
1. `just audit verikernel`
2. `./script/verify exec bash -lc 'cargo test --offline --locked -p verikernel-cli --tests --release'`
3. Verify `audit_slice.sh --blind-only --base <MAIN_SHA>` exits 0, commit cleanly on `<BLIND_BRANCH>`, and summarize shapes, register/0B-spill receipts, and negative twins.
```

---

## 4. Independent Adversarial Spec and TCB Review

Use whenever proposing a TCB/spec change or auditing a major new proof surface. Prompt an independent Codex session read-only:

```text
Perform a read-only adversarial soundness, vacuity, and generality review of `<TARGET_PATHS>` (commit `<SHA>`).
Focus ONLY on concrete issues with exact file:line citations and a falsifying witness or counterexample:
1. Vacuous preconditions, missing domain/range assumptions (including real checkpoint weight outliers outside `CoreValueRange`), or unreachable/unconstrained execution models;
2. Semantics drift between ideal OpSpec math, physical PTX/hardware modeling, and real sm_90a/sm_120a behavior — specifically checking intermediate BF16 quantization vs. F32 internal accumulation drift, full-buffer `InOut` write obligations vs. sparse write-set/frame preservation, and signed-zero (`-0.0`) preservation in bit-exact copies;
3. Hidden fixed-dimension/tile hardcoding, syntactic AST-template fragility or fusion bottlenecks, and unverified bypasses between checker certificates and CLI packagers/runtime consumers.
Do NOT list speculative stylistic nits or low-ROI hypotheticals without a concrete exploit or blocking consumer scenario.
```

**Orchestrator Critical-Absorption Filter (mandatory after receiving Codex review)**:
- **Accept and fix**: Concrete soundness holes, vacuous `requires`, missing negative controls, hardcoded model widths, or unbridged packager/consumer boundaries.
- **Reject and discard**: Speculative generalizations with no consumer, stylistic churn in verified files, or hypothetical hardware edge cases outside the approved threat/execution model.
