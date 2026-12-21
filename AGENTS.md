# AGENTS.md — Repository Engineering Conventions & Coding Agent Rules

This file is the authoritative engineering specification for all human developers and Coding Agents working in this repository. Read it before making any changes.

---

## 1. Repository Map & Read-Only Boundaries

```text
.
├── vericache/            # Verus (Z3) verified 4-tier persistent cache (read-only for VeriEngine tasks by default)
│   ├── tokens/           # vericache-tokens  — Verus verified linear/fractional tokens, frame geometry & DropInbox
│   ├── kernel/           # vericache-kernel  — Verus verified SlotMonitor state machine & 4-tier invariants (--no-cheating)
│   ├── drivers/          # vericache-drivers — Verus verified DriverGate & 5 pure-Rust dlopen FFI modules (0 C, 0 build.rs)
│   └── api/              # vericache         — Sans-IO verified facade (move-only tickets, StageDag, TenantQuota, ReadOnlySlab, RDMA MW)
├── verimath/             # VeriMath — target-independent operator mathematics (Verus / Z3)
│   ├── model/            # verimath-model              — Declarative math, exact numbers, analysis and rounding
│   └── check/            # verimath-check              — Verified numerical and algebraic algorithms
├── verikernel/           # VeriKernel — Hopper and Blackwell PTX semantics, verified components, typed DSL and certified packager
│   ├── model/            # verikernel-model            — Declarative launch, target profiles, PTX IR, execution, satisfaction and encoding
│   ├── format/           # verikernel-format           — Verified structural lowering and PTX encoding
│   ├── check/            # verikernel-check            — Verified physical checking components and byte binding
│   ├── dsl/              # verikernel                  — Production lifetime-branded typed PTX authoring API and generated `PUBLIC_API.rs`
│   └── cli/              # verikernel-cli              — Certified `.cubin` assembler (`ptxas` zero-spill) and `OpCandidate` JSON packager
├── tools/                # Optional VeriKernel simulation tools
│   └── ptx-sim/          # verikernel-sim               — Untrusted CPU PTX simulator, numerical codecs and experiments (no runtime or verifier deps)
├── veriengine/           # VeriEngine — model-agnostic shared inference runtime core
│   ├── pool/             # veriengine-pool     — Pure CPU byte-level state pool & VeriCache bridge
│   ├── step/             # veriengine-step     — Pure CPU typed-ID StepGraph IR, static verifier, schedule & workspace planner (zero IO/TOML)
│   ├── weights/          # veriengine-weights  — Pure CPU safetensors pread I/O, WeightBind/WeightBindings & RankAssignment
│   ├── opt/              # veriengine-opt      — Pure CPU unified OpPatch, OpCandidate, GraphPass, OptRecipe & Profile compiler
│   ├── cuda/             # veriengine-cuda     — Sole CUDA crate in the repo (runtime dlopen, .cubin/.nv_fatbin loader & peer SASS scan)
│   ├── runtime/          # veriengine-runtime  — Online GPU execution runtime & continuous-batching scheduler (zero CLI/HTTP/debug APIs)
│   ├── verify/           # veriengine-verify   — Pure CPU correctness verification (.logits baselines, corpora, 64B write-set span diff, op sandbox)
│   ├── bench/            # veriengine-bench    — Pure CPU benchmarking, JSONL step-trace I/O, workload synthesis, minimal when DP & CUPTI summary
│   ├── sim/              # veriengine-sim      — Pure CPU calibrated scheduler/VeriCache simulator, property tests & anonymized request-trace writer
│   ├── contract/         # veriengine-contract — Pure CPU northbound Step Contract, ServingBindings, RequestLedger, sampling & StepTraceSink
│   ├── cli/              # veriengine-cli      — Frontend-free CLI & offline verification/debug adapters (verify / logits / diff / sandbox / workload / bench / run)
│   ├── serve/            # veriengine-serve    — Optional edge server reusing upstream Rust frontend (excluded from default-members)
│   ├── sdk/              # veriengine          — Curated pure-CPU-default public SDK facade (`step`/`weights`/`model`/`policy`, optional `cli`/`serve`) + `api/{INDEX.md,model.rs,policy.rs,edge.rs,schemas.md}`
│   ├── testing/          # veriengine-testing  — Dev-only pure-CPU-default integration, verification, simulation & whitebox test facade (`[dev-dependencies]` only; optional `gpu`/`serve`) + `api/{sim.rs,cpu.rs,gpu.rs}`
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
   - `veriengine/*` tasks must NEVER edit `vericache/` source files. Any required storage capability must be reviewed and landed as a dedicated `vericache/api` facade task first.
   - `veriengine/*` crates may depend ONLY on `vericache` (`vericache/api`) public exports. Cargo DAG and feature audits (`veriengine/scripts/audit_core.py`) forbid depending on internal VeriCache crates (`vericache-tokens`, `vericache-kernel`, `vericache-drivers`, `io-uring`).
   - Direct `VeriCache` construction, mutation/stream/eviction/transfer methods, and raw cross-stream fence bridges are confined strictly to `veriengine-pool`, `veriengine/cuda/src/cache.rs`, and `veriengine-testing` / integration `tests/` (raw `EventFence::raw_handle()` has been removed; GPU stream waits flow exclusively through `VeriCache::stream_wait_fences` / `CacheSession::apply_copy_plan[_async]`) — enforced via crate-wide `clippy.toml` (`disallowed-types` / `disallowed-methods`) on `veriengine-{weights,opt,contract,verify,bench,sim,runtime,cli,serve}` and `veriengine` (`veriengine/sdk`), via scoped `ast-grep` (`no-direct-vericache-ops`, parity-checked in `audit_core.py`) on `veriengine/cuda/src/` excluding `src/cache.rs`, and by compile-time physical isolation on `model-package` (which depends only on `veriengine` in `[dependencies]`). `veriengine-weights`, `veriengine-opt`, `veriengine-verify`, `veriengine-bench`, `veriengine-runtime`, `veriengine-cli`, `veriengine-serve`, `veriengine`, and model packages must NEVER declare a direct `[dependencies]` entry on `vericache`.
2. **Sole CUDA & `unsafe` Boundary**:
   - `veriengine-pool`, `veriengine-step`, `veriengine-weights`, `veriengine-opt`, `veriengine-verify`, `veriengine-bench`, `veriengine-sim`, and `veriengine-contract` MUST remain **zero-CUDA and zero-`unsafe`** (including zero `vericache/cuda` feature activation under single-package resolution `cargo tree -p <pkg> --edges normal,dev,build`; unified workspace builds may merge `vericache/cuda` via `veriengine-cuda`, while build-time CUDA linkage stays strictly forbidden across the entire local closure).
   - `veriengine-cuda` is the ONLY `veriengine/*` crate allowed to touch CUDA or enable `vericache/cuda`: neither `veriengine-cuda` nor any reachable local dependency (including `vericache-drivers`) may **link** `libcuda`, `libcudart`, `libcublas`, `libnccl`, `libcupti`, `libibverbs`, or `liburing` at build time (all Driver / cuBLASLt / NCCL / CUPTI / Verbs symbols are loaded exclusively via runtime `dlopen` / direct syscalls), ensuring CPU-only hosts can compile the full workspace and run all CPU tests.
   - Dynamic/stream-ordered CUDA allocations (`no-dynamic-cuda-alloc`) are forbidden everywhere; raw CUDA allocation and VMM mapping APIs (`no-raw-cuda-alloc`) are confined strictly to `veriengine/cuda/src/sys/{dlopen.rs, memory.rs}`. Synchronous offline debug/benchmark wrappers (`veriengine_cuda::debug::{EngineDebug, StatePoolDebug, L2CacheFlusher}`) are confined to `veriengine/cuda/src/`, `veriengine/cli/src/{span_driver.rs, debug_driver.rs, commands/bench.rs}`, and `veriengine-testing` / integration `tests/` — enforced via crate-wide `clippy.toml` (`disallowed-types`) on `veriengine-{runtime,serve}` and `veriengine` (`veriengine/sdk`), via scoped `ast-grep` (`no-debug-engine-api`) on `veriengine/cli/src/`, and by compile-time physical isolation on `model-package`.
   - Within `veriengine/cuda/src/`, `unsafe` AST sites are mechanically confined strictly to `veriengine/cuda/src/sys/` and `veriengine/cuda/src/cache.rs` (via scoped `unsafe-sites` exclusion). Every `unsafe` AST site in `veriengine/cuda/src/` must have an immediately adjacent `// SAFETY:` comment enumerating the exact invariants it relies on (extracted via `ast-grep` `unsafe-sites.yml --json`), and `veriengine-cuda` enforces `#![deny(clippy::undocumented_unsafe_blocks, clippy::multiple_unsafe_ops_per_block)]` so each `unsafe` block isolates a single unsafe operation. Integration tests under `veriengine/cuda/tests/` and all other workspace crates/templates must declare unconditional `#![forbid(unsafe_code)]` on every Cargo target entry file; every registered crate target must also declare `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]` paired with `no-allow-disallowed-lint` so hand-written `#[allow(...)]` / `#[expect(...)]` cannot bypass `clippy.toml` redlines while upstream derive macros (such as `clap`) remain compatible. Crate-local `clippy.toml` files are generated from a single source of truth (`TIER_POLICIES` in `veriengine/scripts/audit_core.py`) via `just audit sync-clippy`.
3. **Explicit Crate Dependency DAG & User-Space Package Isolation**:
   - Every workspace crate under `veriengine/*` and `templates/*` must be registered explicitly in `CRATE_TIER_MAP` (`veriengine/scripts/audit_core.py`); unregistered crates fail closed.
   - Direct `[dependencies]` entries between core crates must obey the unidirectional DAG (`veriengine-step` → `veriengine-{weights,opt,contract,verify,bench,sim,cuda,runtime}`; `veriengine-weights` → `veriengine-{contract,cuda,runtime,cli}`; `veriengine-opt` → `veriengine-{verify,bench,cli}`; `veriengine-pool` → `veriengine-{contract,sim,cuda,runtime}`; `veriengine-contract` → `veriengine-{verify,bench,sim,runtime,cli,serve}`; `veriengine-runtime` → `veriengine-{step,weights,pool,contract,cuda}` with zero `veriengine-opt`, `veriengine-verify`, `veriengine-bench`, `veriengine-sim`, `clap`, HTTP, or `no-debug-engine-api` exemptions; `veriengine-cli` → `veriengine-{step,weights,opt,pool,contract,verify,bench,runtime,cuda}` with zero direct `vericache`; `veriengine-serve` → `veriengine-{contract,runtime}` outside `default-members` with zero `veriengine-cli`, `veriengine-verify`, `veriengine-bench`, or `veriengine-sim`; `veriengine` (`veriengine/sdk`) → pure-CPU-default (`default = []`) curated production SDK facade with zero `veriengine-cuda`, `vericache`, `veriengine-opt`, `veriengine-verify`, `veriengine-bench`, or `veriengine-sim`, and opt-in `cli` / `serve` features; `veriengine-testing` (`veriengine/testing`) → dev-only pure-CPU-default (`default = []`) test facade with CPU-only `vericache` and opt-in `gpu` / `serve` features; model packages and policy templates → **solely `veriengine`** in `[dependencies]` and **`veriengine-testing`** in `[dev-dependencies]`, with zero direct dependencies on internal `veriengine-*` crates, `veriengine-cuda`, or `vericache`).
   - Compiler-verified role-scoped API references are generated from `rustdoc` JSON via `just audit sync-api` and verified byte-for-byte in CI via `just audit api`: `veriengine/sdk/api/{INDEX.md, model.rs, policy.rs, edge.rs, schemas.md}` (role routing index, curated production SDK headers with key trait/`From`/operator impls, and exact `#[serde(...)]` wire schemas), `veriengine/testing/api/{sim.rs, cpu.rs, gpu.rs}` (dev-only simulation, CPU, and GPU test harness headers), and `verikernel/dsl/PUBLIC_API.rs` (`verikernel` Hopper and Blackwell typed PTX authoring API). Both `veriengine` and `veriengine-testing` enforce four fail-closed CI redlines (`max_module_depth <= 1`, `max_items_per_module <= 38`, strict signature closure + doc hygiene + `undocumented_items == 0`, and template BFS reachability), and `veriengine/scripts/audit_core.py` monotonically ratchets `sdk_surface_units`, `testing_surface_units`, and all six role-file line counts in `veriengine/scripts/metrics_baseline.json`. Developers and Coding Agents should start at `veriengine/sdk/api/INDEX.md` and read only the role file(s) matching their task rather than browsing internal crate implementations.
4. **Strict Model-Agnostic Shared Core**:
   - `veriengine/*` source and tests must NEVER contain concrete model names or hardcoded buffer/program literals (e.g., `"token_ids"`, `"prefill"`, `"decode"`). The driver projects everything solely from `StepGraph` and external `ServingBindings`.
   - Target NVIDIA CUDA natively; do NOT introduce a cross-vendor GPU HAL.
5. **Preserve All 5 Multi-GPU Anti-Rework Constraints From Day One**:
   - Allocate state pools with CUDA VMM at permanent fixed device addresses (never VMM-remap at runtime);
   - Keep group-sharded weight `bind` syntax (so single-GPU and TP/EP share one loader);
   - Strictly split `enqueue` and `synchronize` in the runtime API;
   - Enforce `EP Free-Running` fixed collective chains and restrict all cross-GPU collectives and `peer` accesses to `lane 0`;
   - When ahead-of-time launch is active, monitoring threads must NEVER call any CUDA Driver API (including dropping objects that own CUDA handles).
6. **Edge Dependency Isolation**:
   - Keep `veriengine-serve` (and upstream HTTP/text frontend crates) outside Cargo `default-members` so core builds stay fast.

---

## 3. Language, Rust Style & Engineering Discipline

- **English-Only Git Artifacts**:
  - **Everything tracked in git** — source code, comments, docstrings, error messages, CLI output, documentation, `templates/`, `.agents/skills/`, `lessons.md`, and git commit messages — MUST be written in clear, concise **English**.
- **Standard Domain Naming (No Planning Labels or Invented Jargon)**:
  - Name modules, types, functions, files, and tests using standard, widely understood systems/ML domain terminology rather than invented metaphors or idiosyncratic labels.
  - Never leak roadmap milestones, planning tags, or doc-numbering prefixes into source code, comments, identifiers, filenames, directory names, error messages, or tests.
- **Minimalism & Deletion First**:
  - **Avoid speculative generality and premature optimization**: do not invent abstractions, traits, or wrappers for a single caller; optimize only when backed by real measurements (except the explicit invariants in §2).
  - Delete obsolete code rather than keeping compatibility shims, dead flags, or unused branches. Keep modules single-purpose and files/functions short and focused.
- **Strict Determinism**:
  - `veriengine/*` bans `std::collections::HashMap`, `HashSet`, and `RandomState` via crate-local `clippy.toml` locked with `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]` and `no-allow-disallowed-lint`; always use `BTreeMap` / `BTreeSet` to eliminate hash-order nondeterminism.
  - Pure host crates (`veriengine-step`, `veriengine-weights`, `veriengine-opt`, `veriengine-pool`, `veriengine-contract`, `veriengine-verify`, `veriengine-bench`, `veriengine-sim`, and `policy` templates) must NEVER read wall-clock time (`SystemTime` / `Instant`, banned via `clippy.toml`) or unseeded randomness (`fastrand` must keep `default-features = false` so `global_rng` / `Rng::new` / `Default` are compiled out, and `rand` / `getrandom` are forbidden in Cargo DAG); timing measurement stays at the `veriengine-cli` / `veriengine-runtime` / `veriengine-cuda` edge while pure verification, scoring, and scheduling logic consumes caller-supplied logical steps and measured durations.
- **Parse, Don't Validate**:
  - Validate invariants once at construction and carry proof in types (`VerifiedStepGraph`, `Lease`, `FrozenNode`, `Hydrating`). Do not re-check on hot paths, do not look up by string on hot paths, and never pass raw page IDs across modules.
  - Static verifiers must collect and report **all** errors in a single pass rather than stopping at the first error.
- **Explicit Error Attribution & No Panics**:
  - Production library and binary targets deny `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::todo`, `clippy::unimplemented`, and `clippy::dbg_macro` under `not(test)`; non-CLI library targets also deny `clippy::print_stdout` so `stdout` remains exclusively owned by `veriengine-cli`'s structured fact protocol.
  - Classify runtime errors into five explicit blame categories: `Verify` (graph/config error), `KernelArtifact` (missing cubin, hash mismatch, ABI mismatch, forbidden SASS), `WeightArtifact` (checkpoint vs `bind` mismatch), `CallerApi` (out-of-bounds/missing input), and `CudaDriver` (driver/hardware failure). Always name the offending object with expected vs actual values.

---

## 4. Container Builds, Verification Gates & GPU Rules

Use the pinned containers rather than ad-hoc host toolchains: `script/verify` for formal gates and all VeriKernel work, `script/dev` for general development, or the corresponding root `just` recipes:

| Task | Command | Notes |
|---|---|---|
| Full workspace compile check | `just check workspace` | Checks compilation across all workspace crates |
| `VeriCache` formal gate | `just check vericache` | Z3 verification + `--no-cheating` + AST/TCB audit |
| `VeriKernel` formal gate | `just check verikernel` (audit only: `just audit verikernel`) | Verus/Z3 `--no-cheating` on five verified roots, AST/TCB audit over both models, both checkers, format, CLI and optional tools, `verusfmt` / package-scoped `cargo fmt`, Clippy and CPU tests |
| `veriengine` CPU gate | `just check veriengine` | `fmt --check` + `clippy -D warnings` + `ast-grep` redline audit + all CPU unit, property, and template `cpu_gate` tests |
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
   - All `veriengine-cli` verification and benchmark commands follow one output contract: `stderr` carries progress logs only; `stdout` emits one structured fact per line (`<section> · <fields> · <duration>`); the final line starts with a verdict token — `PASS` (exit `0`), `FAIL` (exit `1`), or `INCONCLUSIVE` (exit `2`) — with `--json` support.
3. **Permanent Knowledge Capture (`lessons.md`)**:
   - Whenever a real GPU driver bug, numerical drift, multi-GPU deadlock, or state-machine counterexample is resolved, record **"Symptom → Root Cause → Permanent Rule + Regression Gate"** in `lessons.md` and index it in the relevant layer's `.agents/skills/`.
