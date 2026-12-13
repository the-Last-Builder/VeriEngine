# AGENTS.md — Repository Engineering Conventions & Coding Agent Rules

This file is the authoritative engineering specification for all human developers and Coding Agents working in this repository. Read it before making any changes.

---

## 1. Repository Map & Read-Only Boundaries

```text
.
├── vericache/            # Verus dual-SMT (Z3 ∧ CVC5) verified 4-tier persistent cache (read-only for makos tasks by default)
│   ├── tokens/           # vericache-tokens  — Verus dual-SMT verified linear/fractional tokens, frame geometry & DropInbox
│   ├── kernel/           # vericache-kernel  — Verus dual-SMT verified SlotMonitor state machine & 4-tier invariants (--no-cheating)
│   ├── drivers/          # vericache-drivers — Verus dual-SMT verified DriverGate & 5 pure-Rust dlopen FFI modules (0 C, 0 build.rs)
│   └── api/              # vericache         — Sans-IO verified facade (move-only tickets, StageDag, TenantQuota, ReadOnlySlab, RDMA MW)
├── verikernel/           # Verus dual-SMT (Z3 ∧ CVC5) formal verifier & isolated pure-std authoring eDSL for sm_120a PTX kernels
│   ├── core/             # verikernel-core — Zero-TCB Verus-verified Canonical-PTX IR & certified VC generator
│   ├── verifier/         # verikernel      — Pure-CPU PTX parser, OpSpec, silicon-calibrated simulator & dual-SMT verifier
│   ├── dsl/              # verikernel-dsl  — Strictly isolated zero-dependency pure-std sm_120a PTX authoring eDSL + `PUBLIC_API.rs`
│   └── cli/              # verikernel-cli  — Thin 2-subcommand CLI (`verify` / `compile`) & sole `makos` `OpCandidate` adapter
├── makos/                # Model-agnostic shared inference runtime core
│   ├── pool/             # makos-pool     — Pure CPU byte-level state pool & VeriCache bridge
│   ├── step/             # makos-step     — Pure CPU typed-ID StepGraph IR, static verifier, schedule & workspace planner (zero IO/TOML)
│   ├── weights/          # makos-weights  — Pure CPU safetensors pread I/O, WeightBind/WeightBindings & RankAssignment
│   ├── opt/              # makos-opt      — Pure CPU unified OpPatch, OpCandidate, GraphPass, OptRecipe & Profile compiler
│   ├── cuda/             # makos-cuda     — Sole CUDA crate in the repo (runtime dlopen, .cubin/.nv_fatbin loader & peer SASS scan)
│   ├── runtime/          # makos-runtime  — Online GPU execution runtime & continuous-batching scheduler (zero CLI/HTTP/debug APIs)
│   ├── verify/           # makos-verify   — Pure CPU correctness verification (.logits baselines, corpora, 64B write-set span diff, op sandbox)
│   ├── bench/            # makos-bench    — Pure CPU benchmarking, JSONL step-trace I/O, workload synthesis, minimal when DP & CUPTI summary
│   ├── sim/              # makos-sim      — Pure CPU calibrated scheduler/VeriCache simulator, property tests & anonymized request-trace writer
│   ├── contract/         # makos-contract — Pure CPU northbound Step Contract, ServingBindings, RequestLedger, sampling & StepTraceSink
│   ├── cli/              # makos-cli      — Frontend-free CLI & offline verification/debug adapters (verify / logits / diff / sandbox / workload / bench / run)
│   ├── serve/            # makos-serve    — Optional edge server reusing upstream Rust frontend (excluded from default-members)
│   ├── sdk/              # makos          — Curated pure-CPU-default public SDK facade (`step`/`weights`/`model`/`policy`, optional `cli`/`serve`) + `api/{INDEX.md,model.rs,policy.rs,edge.rs,schemas.md}`
│   ├── testing/          # makos-testing  — Dev-only pure-CPU-default integration, verification, simulation & whitebox test facade (`[dev-dependencies]` only; optional `gpu`/`serve`) + `api/{sim.rs,cpu.rs,gpu.rs}`
│   └── rules/            # ast-grep architectural redline rules
├── templates/            # Layered executable Agent templates (gated in main CI)
│   ├── kernel/           # Single/fused kernel authoring & verification template
│   ├── step-graph/       # StepGraph splicing, when-tiling, multi-lane/PDL & Profile optimization template
│   ├── model-package/    # One-Shot standalone model package scaffold (includes exact-oracle Toy model)
│   ├── policy/           # Pure functional scheduling & VeriCache policy template (CPU simulation gated)
│   └── topology/         # Multi-GPU parallelism (TP/EP/CP/PP) & P/D handoff topology template
├── script/               # Thin container wrapper entrypoints (script/{dev,verify,perf,bench} + lib/container.sh)
├── image/                # Pinned dev/verify/perf/bench container definitions (CUDA 13.0.2 + Rust 1.99.1)
└── archive/              # Local archived legacy code (.gitignored; NEVER read, cite, copy, or scan)
```

> **Important**: Every production `(model × hardware)` engine evolves in its own **independent git repository** and is **never merged into this main repository**. This repository maintains only the shared runtime core, the 5 standard templates above, and minimal reference samples (1 exact-oracle Toy model + 1 frontier reference model).

---

## 2. Non-Negotiable Architectural Redlines (Mechanically Enforced in CI)

1. **`VeriCache` Facade & Layer Isolation**:
   - `makos/*` tasks must NEVER edit `vericache/` source files. Any required storage capability must be reviewed and landed as a dedicated `vericache/api` facade task first.
   - `makos/*` crates may depend ONLY on `vericache` (`vericache/api`) public exports. Cargo DAG and feature audits (`makos/scripts/audit_core.py`) forbid depending on internal VeriCache crates (`vericache-tokens`, `vericache-kernel`, `vericache-drivers`, `io-uring`) and forbid activating the `vericache/internals` feature anywhere.
   - Direct `VeriCache` construction, mutation/stream/eviction/transfer methods (`VeriCache`, `ArenaView`), and raw cross-stream fence bridges are confined strictly to `makos-pool`, `makos/cuda/src/cache.rs`, and `makos-testing` / integration `tests/` (raw `EventFence::raw_handle()` has been removed; GPU stream waits flow exclusively through `VeriCache::stream_wait_fences` / `CacheSession::apply_copy_plan[_async]`) — enforced via crate-wide `clippy.toml` (`disallowed-types` / `disallowed-methods`) on `makos-{weights,opt,contract,verify,bench,sim,runtime,cli,serve}` and `makos` (`makos/sdk`), via scoped `ast-grep` (`no-direct-vericache-ops`) on `makos/cuda/src/` excluding `src/cache.rs`, and by compile-time physical isolation on `model-package` (which depends only on `makos` in `[dependencies]`). `makos-weights`, `makos-opt`, `makos-verify`, `makos-bench`, `makos-runtime`, `makos-cli`, `makos-serve`, `makos`, and model packages must NEVER declare a direct `[dependencies]` entry on `vericache`.
2. **Sole CUDA & `unsafe` Boundary**:
   - `makos-pool`, `makos-step`, `makos-weights`, `makos-opt`, `makos-verify`, `makos-bench`, `makos-sim`, and `makos-contract` MUST remain **zero-CUDA and zero-`unsafe`** (including zero `vericache/cuda` feature activation under single-package resolution `cargo tree -p <pkg> --edges normal,dev,build`; unified workspace builds may merge `vericache/cuda` via `makos-cuda`, while build-time CUDA linkage stays strictly forbidden across the entire local closure).
   - `makos-cuda` is the ONLY `makos/*` crate allowed to touch CUDA or enable `vericache/cuda`: neither `makos-cuda` nor any reachable local dependency (including `vericache-drivers`) may **link** `libcuda`, `libcudart`, `libcublas`, `libnccl`, `libcupti`, `libibverbs`, or `liburing` at build time (all Driver / cuBLASLt / NCCL / CUPTI / Verbs symbols are loaded exclusively via runtime `dlopen` / direct syscalls), ensuring CPU-only hosts can compile the full workspace and run all CPU tests.
   - Dynamic/stream-ordered CUDA allocations (`no-dynamic-cuda-alloc`) are forbidden everywhere; raw CUDA allocation and VMM mapping APIs (`no-raw-cuda-alloc`) are confined strictly to `makos/cuda/src/sys/{dlopen.rs, memory.rs}`. Synchronous offline debug/benchmark wrappers (`makos_cuda::debug::{EngineDebug, StatePoolDebug, L2CacheFlusher}`) are confined to `makos/cuda/src/`, `makos/cli/src/{span_driver.rs, debug_driver.rs, commands/bench.rs}`, and `makos-testing` / integration `tests/` — enforced via crate-wide `clippy.toml` (`disallowed-types`) on `makos-{runtime,serve}` and `makos` (`makos/sdk`), via scoped `ast-grep` (`no-debug-engine-api`) on `makos/cli/src/`, and by compile-time physical isolation on `model-package`.
   - Within `makos/cuda/src/`, `unsafe` AST sites are mechanically confined strictly to `makos/cuda/src/sys/` and `makos/cuda/src/cache.rs` (via scoped `unsafe-sites` exclusion). Every `unsafe` AST site in `makos/cuda/src/` must have an immediately adjacent `// SAFETY:` comment enumerating the exact invariants it relies on (extracted via `ast-grep` `unsafe-sites.yml --json`), and `makos-cuda` enforces `#![deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]` so each `unsafe` block isolates a single unsafe operation. Integration tests under `makos/cuda/tests/` and all other workspace crates/templates must declare unconditional `#![forbid(unsafe_code)]` on every Cargo target entry file; every registered crate target must also declare `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]` paired with `no-allow-disallowed-lint` so hand-written `#[allow(...)]` / `#[expect(...)]` cannot bypass `clippy.toml` redlines while upstream derive macros (such as `clap`) remain compatible. Crate-local `clippy.toml` files are generated from a single source of truth (`TIER_POLICIES` in `makos/scripts/audit_core.py`) via `just audit sync-clippy`.
3. **Explicit Crate Dependency DAG & User-Space Package Isolation**:
   - Every workspace crate under `makos/*` and `templates/*` must be registered explicitly in `CRATE_TIER_MAP` (`makos/scripts/audit_core.py`); unregistered crates fail closed.
   - Direct `[dependencies]` entries between core crates must obey the unidirectional DAG (`makos-step` → `makos-{weights,opt,contract,verify,bench,sim,cuda,runtime}`; `makos-weights` → `makos-{contract,cuda,runtime,cli}`; `makos-opt` → `makos-{verify,bench,cli}`; `makos-pool` → `makos-{contract,sim,cuda,runtime}`; `makos-contract` → `makos-{verify,bench,sim,runtime,cli,serve}`; `makos-runtime` → `makos-{step,weights,pool,contract,cuda}` with zero `makos-opt`, `makos-verify`, `makos-bench`, `makos-sim`, `clap`, HTTP, or `no-debug-engine-api` exemptions; `makos-cli` → `makos-{step,weights,opt,pool,contract,verify,bench,runtime,cuda}` with zero direct `vericache`; `makos-serve` → `makos-{contract,runtime}` outside `default-members` with zero `makos-cli`, `makos-verify`, `makos-bench`, or `makos-sim`; `makos` (`makos/sdk`) → pure-CPU-default (`default = []`) curated production SDK facade with zero `makos-cuda`, `vericache`, `makos-opt`, `makos-verify`, `makos-bench`, or `makos-sim`, and opt-in `cli` / `serve` features; `makos-testing` (`makos/testing`) → dev-only pure-CPU-default (`default = []`) test facade with CPU-only `vericache` and opt-in `gpu` / `serve` features; model packages and policy templates → **solely `makos`** in `[dependencies]` and **`makos-testing`** in `[dev-dependencies]`, with zero direct dependencies on internal `makos-*` crates, `makos-cuda`, or `vericache`).
   - Compiler-verified role-scoped API references are generated from `rustdoc` JSON via `just audit sync-api` and verified byte-for-byte in CI via `just audit api`: `makos/sdk/api/{INDEX.md, model.rs, policy.rs, edge.rs, schemas.md}` (role routing index, curated production SDK headers with key trait/`From`/operator impls, and exact `#[serde(...)]` wire schemas), `makos/testing/api/{sim.rs, cpu.rs, gpu.rs}` (dev-only simulation, CPU, and GPU test harness headers), and `verikernel/dsl/PUBLIC_API.rs` (`verikernel-dsl` Blackwell `sm_120a` PTX eDSL header). Both `makos` and `makos-testing` enforce four fail-closed CI redlines (`max_module_depth <= 1`, `max_items_per_module <= 38`, strict signature closure + doc hygiene + `undocumented_items == 0`, and template BFS reachability), and `makos/scripts/audit_core.py` monotonically ratchets `sdk_surface_units`, `testing_surface_units`, and all six role-file line counts in `makos/scripts/metrics_baseline.json`. Developers and Coding Agents should start at `makos/sdk/api/INDEX.md` and read only the role file(s) matching their task rather than browsing internal crate implementations.
4. **Strict Model-Agnostic Shared Core**:
   - `makos/*` source and tests must NEVER contain concrete model names (e.g., `qwen`, `llama`, `inkling`) or hardcoded buffer/program literals (e.g., `"token_ids"`, `"prefill"`, `"decode"`). The driver projects everything solely from `StepGraph` and external `ServingBindings`.
   - Target NVIDIA CUDA natively; do NOT introduce a cross-vendor GPU HAL.
5. **Preserve All 5 Multi-GPU Anti-Rework Constraints From Day One**:
   - Allocate state pools with CUDA VMM at permanent fixed device addresses (never VMM-remap at runtime);
   - Keep group-sharded weight `bind` syntax (so single-GPU and TP/EP share one loader);
   - Strictly split `enqueue` and `synchronize` in the runtime API;
   - Enforce `EP Free-Running` fixed collective chains and restrict all cross-GPU collectives and `peer` accesses to `lane 0`;
   - When ahead-of-time launch is active, monitoring threads must NEVER call any CUDA Driver API (including dropping objects that own CUDA handles).
6. **Edge Dependency Isolation**:
   - Keep `makos-serve` (and upstream HTTP/text frontend crates) outside Cargo `default-members` so core builds stay fast.

---

## 3. Language, Rust Style & Engineering Discipline

- **English-Only Git Artifacts**:
  - **Everything tracked in git** — source code, comments, docstrings, error messages, CLI output, documentation, `templates/`, `.agents/skills/`, `lessons.md`, and git commit messages — MUST be written in clear, concise **English**.
- **Standard Domain Naming (No Planning Labels or Invented Jargon)**:
  - Name modules, types, functions, files, and tests using standard, widely understood systems/ML domain terminology rather than invented metaphors or idiosyncratic labels.
  - Never leak roadmap milestones, phase tags, or doc-numbering prefixes (e.g., `M0`–`M3`, `Phase 1`, `L0`–`L4`, `Step 1`, `P0`, `v1`/`v2`) into source code, comments, identifiers, filenames, directory names, error messages, or tests.
- **Minimalism & Deletion First**:
  - **Avoid speculative generality and premature optimization**: do not invent abstractions, traits, or wrappers for a single caller; optimize only when backed by real measurements (except the explicit invariants in §2).
  - Delete obsolete code rather than keeping compatibility shims, dead flags, or unused branches. Keep modules single-purpose and files/functions short and focused.
- **Strict Determinism**:
  - `makos/*` bans `std::collections::HashMap`, `HashSet`, and `RandomState` via crate-local `clippy.toml` locked with `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]` and `no-allow-disallowed-lint`; always use `BTreeMap` / `BTreeSet` to eliminate hash-order nondeterminism.
  - Pure host crates (`makos-step`, `makos-weights`, `makos-opt`, `makos-pool`, `makos-contract`, `makos-verify`, `makos-bench`, `makos-sim`, and `policy` templates) must NEVER read wall-clock time (`SystemTime` / `Instant`, banned via `clippy.toml`) or unseeded randomness (`fastrand` must keep `default-features = false` so `global_rng` / `Rng::new` / `Default` are compiled out, and `rand` / `getrandom` are forbidden in Cargo DAG); timing measurement stays at the `makos-cli` / `makos-runtime` / `makos-cuda` edge while pure verification, scoring, and scheduling logic consumes caller-supplied logical steps and measured durations.
- **Parse, Don't Validate**:
  - Validate invariants once at construction and carry proof in types (`VerifiedStepGraph`, `Lease`, `FrozenNode`, `Hydrating`). Do not re-check on hot paths, do not look up by string on hot paths, and never pass raw page IDs across modules.
  - Static verifiers must collect and report **all** errors in a single pass rather than stopping at the first error.
- **Explicit Error Attribution & No Panics**:
  - Production library and binary targets deny `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::todo`, `clippy::unimplemented`, and `clippy::dbg_macro` under `not(test)`; non-CLI library targets also deny `clippy::print_stdout` so `stdout` remains exclusively owned by `makos-cli`'s structured fact protocol.
  - Classify runtime errors into five explicit blame categories: `Verify` (graph/config error), `KernelArtifact` (missing cubin, hash mismatch, ABI mismatch, forbidden SASS), `WeightArtifact` (checkpoint vs `bind` mismatch), `CallerApi` (out-of-bounds/missing input), and `CudaDriver` (driver/hardware failure). Always name the offending object with expected vs actual values.

---

## 4. Container Builds, Verification Gates & GPU Rules

Run all compilation, lints, audits, and tests inside the pinned development container (`script/dev` / `just`) rather than relying on ad-hoc host toolchains:

| Task | Command | Notes |
|---|---|---|
| Full workspace compile check | `just check workspace` | Checks compilation across all workspace crates |
| `VeriCache` formal fast gate | `just check vericache` | Z3 verification + `--no-cheating` + AST/TCB audit |
| `verikernel` formal fast gate | `just check verikernel` | Z3 verification + `--no-cheating` + AST/TCB & DSL isolation audit + `verusfmt` + HW harness compile + clippy + CPU tests |
| `verikernel` dual-SMT gate | `just check verikernel-dual` | Dual-SMT (`Z3 ∧ CVC5`) verification + full `verikernel` audit and test suite |
| `makos` CPU gate | `just check makos` | `fmt --check` + `clippy -D warnings` + `ast-grep` redline audit + all CPU unit, property, and template `cpu_gate` tests |
| External model package audit | `just audit package <repo>` | Enforces the full `model-package` tier gate (DAG allowlist, zero unsafe, zero build-time CUDA link, `clippy.toml`, scoped `ast-grep` rules) |
| Single-GPU container command | `just gpu <id> <cmd>` | Pass the explicitly allocated GPU index |

- **GPU Discipline**:
  - For local lab GPUs, always query and allocate via the lab GPU scheduler before running GPU workloads; never grab unallocated GPUs.
  - For Vast.AI cloud GPUs, use `script/vast`, **strictly require `reliability > 99%` (`> 0.99`)** verified offers, and always run `script/vast down` after finishing so zero billed instances linger.
  - Hardware tests must NEVER silently skip when a GPU or prerequisite is missing — fail explicitly or gate via explicit CPU/GPU test filters.
  - Primary target hardware is **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB)**: note that `sm_120` Tensor Core instructions differ from datacenter B200 (`sm_100a`, e.g. `tcgen05` / 2-CTA cluster). Always tag `.cubin` artifacts with exact `target_sm` and never deploy `sm_100a`-only kernels onto `sm_120`.

---

## 5. Coding Agent Workflow, CLI Output & Lessons Learned

1. **Single-Layer Scope & Escalation**:
   - Before editing, declare whether the task targets the shared core or one template layer (`kernel`, `step-graph`, `model-package`, `policy`, or `topology`) and stay strictly within that layer's allowed paths. Concurrent optimization agents must run in isolated `git worktree`s and emit only small structured artifacts — never race to edit the same main profile.
   - If a task cannot be completed using public interfaces and templates alone, **do NOT hack around the contract** in a model package or upper layer; stop and report the contract gap to fix the core or template properly.
   - Any shared-core API change must update affected `templates/` and `.agents/skills/` in the same change so template CI stays green.
2. **Unified Machine-Friendly CLI Output**:
   - All `makos-cli` verification and benchmark commands follow one output contract: `stderr` carries progress logs only; `stdout` emits one structured fact per line (`<section> · <fields> · <duration>`); the final line starts with a verdict token — `PASS` (exit `0`), `FAIL` (exit `1`), or `INCONCLUSIVE` (exit `2`) — with `--json` support.
3. **Permanent Knowledge Capture (`lessons.md`)**:
   - Whenever a real GPU driver bug, numerical drift, multi-GPU deadlock, or state-machine counterexample is resolved, record **"Symptom → Root Cause → Permanent Rule + Regression Gate"** in `lessons.md` and index it in the relevant layer's `.agents/skills/`.
