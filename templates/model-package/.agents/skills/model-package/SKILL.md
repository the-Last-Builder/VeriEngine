# Model Package Onboarding Skill

This skill guides standalone model package authoring strictly through the curated `veriengine` public SDK (`veriengine` in `[dependencies]`) and dev-only test facade (`veriengine-testing` in `[dev-dependencies]`), without reading shared-core internals or coupling production code to `veriengine-cuda` or `vericache`.

**Read these compiler-verified role-scoped API headers first** (start at `veriengine/sdk/api/INDEX.md`):
- Production SDK (`src/`): `veriengine/sdk/api/model.rs` (`step`, `weights`, `model`) and `veriengine/sdk/api/edge.rs` (`app [cli]`, `serve [serve]`)
- Wire schemas (`profiles/*.toml`, `OpCandidate`, `OptRecipe`): `veriengine/sdk/api/schemas.md`
- Testing & GPU harnesses (`tests/`): `veriengine/testing/api/cpu.rs` (`pool`, `opt`, `verify`, `bench`) and `veriengine/testing/api/gpu.rs` (`gpu [gpu]`, `whitebox [gpu]`, `serve [serve]`)

---

## Mandatory Engineering Redlines (Read First)

1. **Correctness before speed**: Start with clean, conservative ops (prefer `OpBuilder::gemm` and minimal verified `.cubin` kernels). Defer fusion, `when`-range tiling, and multi-lane tuning to downstream kernel/step-graph optimization.
2. **Pass pure-CPU verification before touching GPU weights**: Every change to `state.rs`, `weights.rs`, or `steps.rs` must first pass `veriengine::step::verify`, `GraphRoleBindings::project`, and pure-CPU `Pool` tests (`<5s`) before loading weights on GPU.
3. **Verify numerical alignment before freezing any baseline**: Run exact oracle or HuggingFace PyTorch Eager GPU parity checks before recording any reference `.logits` baseline.
4. **Never mutate a frozen reference baseline**: Once recorded via `veriengine logits record`, lock the reference `.logits` SHA-256 in `profiles/reference.toml`.
5. **Respect multi-GPU anti-rework constraints from day one**:
   - Declare all persistent state strictly inside `StepBuilder` (`paged_state` / `per_seq_state` / `state`) so `veriengine-cuda` allocates permanent fixed-address CUDA VMM pools;
   - Use group-sharded `WeightBind` (`Tensor`, `Concat`, `Interleave`, `ByGroup` + `RankAssignment`) directly against HuggingFace `.safetensors` directories with zero offline weight conversion;
   - Keep every `StepGraph` 100% pure GPU (compute host-side metadata in `ModelPackage::plan_step` before calling GPU execution);
   - Tag every compiled `.cubin` / `.nv_fatbin` artifact with its exact `target_sm` (never deploy `sm_100a`-only binaries onto `sm_120`).

---

## Standard Package Layout

```text
my-model-sm120/
├── Cargo.toml                           # [dependencies]: veriengine (features = ["cli"] or ["serve"]); [dev-dependencies]: veriengine-testing (features = ["gpu"])
├── src/
│   ├── config.rs                        # Typed configuration + Capabilities
│   ├── weights.rs                       # Declarative WeightBindings + veriengine::weights::write_safetensors
│   ├── state.rs                         # Persistent state names and byte-geometry helpers
│   ├── steps.rs                         # Typed-ID StepBuilder reference StepGraph + ServingBindings + dynamic plan_step
│   ├── oracle.rs                        # Optional small exact oracle (included for Toy reference)
│   ├── main.rs                          # Standalone `veriengine` binary (3-stage: try_parse_cli_env -> is_weightless() -> ModelRuntimeBundle::new)
│   └── lib.rs                           # Implements veriengine::model::ModelPackage (zero veriengine-cuda / vericache / veriengine-opt in src/)
├── tests/
│   ├── cpu_gate.rs                      # Pure-CPU VeriCache + Pool + profile gate (#![forbid(unsafe_code)])
│   └── gpu_toy.rs                       # Explicit GPU verification suite (#![forbid(unsafe_code)])
├── kernels/
│   ├── sm_*.sha256                      # Certified device code digests per target
│   └── build_kernels.sh                 # Rechecks canonical frames and pins .cubin / .so (.nv_fatbin)
├── profiles/
│   ├── reference.toml                   # Root anchor profile (`kind = "reference"`, `package`, `target_sm`, optional frozen `[baselines.*]` with `sha256`)
│   └── optimized.toml                   # Candidate profile (`kind = "optimized"`, `inherits = "reference.toml"`, optional offline `graph` & `graph_digest`)
└── bringup/
    ├── align_hf.py                      # Official HF PyTorch Eager (GPU) per-layer & logits alignment
    └── pre_commit_gate.sh               # Automated fmt, clippy, audit-package.sh, CPU gates & optional GPU gate
```

---

## Reproducing the reference artifacts

Run these commands from the repository root in the pinned verification container.

```bash
templates/model-package/kernels/build_kernels.sh sm_120 target/checked-model
VERIENGINE_TOY_ARTIFACTS="$PWD/target/checked-model" cargo run --offline --locked \
  -p veriengine-model-package-template --bin veriengine -- verify --check-artifacts
cargo test --offline --locked --release --manifest-path templates/kernel/Cargo.toml \
  --target-dir target/template-build --test replay -- --nocapture
```

The offline author in `templates/kernel` certifies each dimension and retains the canonical spec, program and launch under `frames/`. It packages an entry once when the emitted PTX bytes agree, records the covered sizes in `catalog.json`, and checks for spills. The build embeds the same verified step binary in the shared library. Use `VERIKERNEL_TEMPLATE_ROOT` to locate the author from a standalone package. From the package root the default artifact directory for the build and CLI is `kernels/build/<target_sm>`. Set `VERIENGINE_TOY_ARTIFACTS` to select a different directory. The only runtime inputs to the module loader are the packaged binaries and pinned SHA-256 identities for `sm_90`, `sm_90a`, `sm_120` or `sm_120a`. Review changes to the author and regenerate the digests with the pinned assembler before updating a catalog.

The reference uses 32 columns, up to 64 vocabulary rows and 64 tokens per batch, at most 128 context tokens, recurrent decay 0.5 and a head multiplier of 0.5 or 1. The planner supplies token indices and physical page offsets. Page zero is valid. A null recurrent slot suppresses recurrent reads and writes. Native matrix products use the engine's GEMM path. Checked FP32 stages implement a degree-nine exponential approximation and Newton reciprocal iterations for the deterministic weights. Each stage has its own input range and rounding contract. CPU replay compares the resulting logits with the independent oracle and checks inactive state bits. Repeat the GPU parity gate for each hardware target and weight change.

## Expected Time Budgets

| Stage | Command | Typical Duration |
|---|---|---|
| Pure-CPU static verification, role projection, `SimScheduler`, `VeriCache` `Pool` gate & redline audit | `bringup/pre_commit_gate.sh` (`cargo test --lib && cargo test --test cpu_gate` + `audit-package.sh`) | `< 5s` |
| Kernel compilation for active GPU `target_sm` | `kernels/build_kernels.sh <target_sm>` | `5–15s` |
| Toy GPU gate (`eager` == `CUDA Graph`, `swap_graph` 0-disk-read hot swap, `VeriCache` 1-hop H2D SHA-256 roundtrip) | `cargo test --test gpu_toy -- --nocapture` | `10–30s` |

---

## Implementing `ModelPackage`

1. **`lib.rs` (`package_id`) & `config.rs`**: Return `env!("CARGO_PKG_NAME")` from `ModelPackage::package_id(&self)` so every `profiles/*.toml` manifest is statically bound to its owning package. Parse model configuration, validate all compiled kernel dimension/alignment bounds inside `validate()`, and return truthful `Capabilities` (set `supports_logprobs` / `supports_logit_mask` to `false` unless end-to-end supported, set `requires_turn_boundaries = true` when declaring any `PerSeq` state, set `max_speculative_tokens` when declaring `OutputRole::DraftTokens`, list `supported_modalities` when supporting multimodal `MediaSpan` + `InputRole::Custom`, and set `tool_parser_hint` when the model uses a registered upstream tool parser).
2. **`state.rs` & Single-Source `StepGraph` State Layout**: `StepGraph.states` is the single source of truth for persistent state — there is no separate `ModelPackage::state_specs()` method. Declare states directly on `StepBuilder` via `b.paged_state(name, bytes_per_token, tokens_per_page)` and `b.per_seq_state(name, bytes_per_seq)` (or `b.state(...)` for exported/sharded pools), and query exact aligned frame strides with `b.paged_frame_bytes()?` and `b.per_seq_frame_bytes()?` (128 B plane alignment, 4096 B frame alignment, matching `PAGED_ARENA` and `PER_SEQ_ARENA` where slot `0` is permanently reserved for `NULL_SLOT_ID = 0`). Kernels indexing `PAGED_ARENA` or `PER_SEQ_ARENA` pointers directly MUST stride physical page/slot IDs by those 4096 B aligned frame strides. If the model declares any `PerSeq` state, checkpoints may only be reused at exact `History::Boundary` token positions.
3. **`weights.rs`**: Map HuggingFace `.safetensors` tensors declaratively via `veriengine::weights::{WeightBindings, WeightBind, RankAssignment}` (`veriengine_testing::sim::{SafetensorsDir, resolve_weight_bind}` validates bindings on CPU in tests). Use `b.staging(...)` (`BufferKind::Staging`) + `b.init_program(...)` (`ProgramKind::Init`) for load-time weight transforms (`Staging` buffers are freed immediately after `Init` finishes) and GPU-initialized constant tables. Keep `Init` kernels in a dedicated init module separate from step kernels so step-kernel rebuilds remain `swap_graph`-compatible.
4. **`steps.rs` & Typed Launch Builders**: Assemble the single reference `StepGraph` inside `ModelPackage::try_new` (returned infallibly by `ModelPackage::reference_graph(&self) -> StepGraph`) using typed-ID `StepBuilder` (`var`, `group`, `input`, `output`, `staging`, `weight`, `weight_derived`, `workspace`, `carry`, `peer_table`, `paged_state`, `per_seq_state`, `module`, `op`, `init_program`, `step_program`), `OpBuilder` (`buf`, `state`, `dim`, `scalar_const`, `local`, `kernel` / `kernel_1d` -> `KernelLaunchBuilder`, `gemm` -> `GemmLaunchBuilder`, `collective` -> `CollectiveLaunchBuilder`), `ProgramBuilder`, and `CallBuilder`. Bind semantic buffer/program roles externally in `ModelPackage::serving_bindings(&self) -> ServingBindings` using first-class roles (`InputRole::{TokenIds, Positions, TokenSeqIndices, PageTable, SlotIds, SeqLens, QueryLens, Custom}`, `OutputRole::{Logits, SampledTokens, DraftTokens, DraftLogits}`, `BatchRole`) — validated in tests via `veriengine_testing::opt::GraphRoleBindings::project` (`Result<_, VerifyErrors>`). For speculative MTP heads, emit `[tokens, K]` or `[seqs, K]` `OutputRole::DraftTokens` (plus optional `OutputRole::DraftLogits` for stochastic residual verification via `veriengine::model::verify_speculative_tokens`); for multimodal inputs, consume `StepBatch::{seq_media_spans, seq_custom_inputs}` in `plan_step` and bind feature tensors via `InputRole::Custom(...)`. Return `StepDispatch::program(STEP_PROGRAM)` from `plan_step`.
5. **Hot Reload (`swap_graph`), Session Interlocks & Unified `VeriCache` Runtime**: Keep resident `Weight`, `Staging`, `StateDecl`, and `Init` program declarations unchanged across kernel/step optimizations so `verify_swap_graph_compatible` and GPU `swap_graph` hot-swap kernels at step boundaries with identical weight device pointers and zero disk reads. In GPU integration tests (`tests/gpu_*.rs`), use `veriengine_testing::gpu::{GpuModelRunner, GpuLogitsRunner, GpuSpanDiffRunner, GpuBenchSide, spawn_gpu_scheduler_with}` and `veriengine_testing::whitebox::{Engine, CacheSession, CacheSessionConfig, EngineDebug, StatePoolDebug}`. Keep all `VeriCache`, `Engine`, and `OpPatch` tests in `tests/` (`#![forbid(unsafe_code)]`) so `src/` stays strictly isolated to `veriengine`.
6. **Static Profile Manifests (`profiles/*.toml`) & Frontend-Free Verification CLI (`veriengine`)**:
   - Author pure static TOML manifests validated by `veriengine_testing::opt::resolve_profile` (see `veriengine/sdk/api/schemas.md` Section 3):
     - Root `profiles/reference.toml`: requires `name`, `kind = "reference"`, `package = env!("CARGO_PKG_NAME")`, and `target_sm`; forbids `inherits` and `gates.kl_budget`; optionally declares frozen `[baselines.<tier>]` (`smoke`, `standard`, `custom`) with `path` and lowercase 64-hex `sha256`.
     - Child `profiles/optimized.toml` / `profiles/batch_invariant.toml`: requires `inherits` resolving to a `reference` root; forbids `[baselines.*]`; optionally specifies an offline materialized `graph` + `graph_digest`, plus `[gates]` (`batch_invariant`, `kl_budget`).
   - Declare `[[bin]] name = "veriengine"` (`src/main.rs`) using the three-stage entrypoint without adding a direct `clap` dependency:
     1. Parse argv first via `veriengine::app::try_parse_cli_env()` (or `try_parse_cli_from`) so `--help` and usage errors exit immediately with zero disk I/O.
     2. Short-circuit weightless subcommands (`verify`, `workload`, `sandbox`, hidden `sandbox-worker`) via `cli_args.is_weightless()` + `veriengine::app::run_weightless_with_package(&pkg, &[artifact_dir], &cli_args)` without reading tokenizers or safetensors weights.
     3. Assemble `veriengine::app::ModelRuntimeBundle::new(Box::new(pkg), weights_path, vocab_size).with_eos_token_ids(...).with_artifact_roots(...).with_layout_tag(...).with_batch_limits(...).with_state_capacity(...).with_state_dtypes(...).with_device(0)` alongside a `veriengine::model::ModelTokenizer` and call `veriengine::app::run_cli_args(&bundle, &tokenizer, &cli_args)`.
   - Seven unified CLI subcommands (`stderr` progress, `stdout` structured facts + `PASS`/`FAIL`/`INCONCLUSIVE`, `--json`, `--report-out`):
     - `veriengine verify [--profile <path.toml> | --graph <path.json>] [--candidate <cand.json>] [--recipe <recipe.toml>] [--emit-graph <compiled.json>] [--check-artifacts] [--check-baselines]` — pure-CPU static profile/graph/recipe verification, role projection, pool layout check, optional graph emission, and optional artifact/baseline SHA-256 verification;
     - `veriengine logits record [--profile <ref.toml>] --corpus smoke|standard --out <ref.logits>` — records frozen `.logits` baselines with self-calibrated batch-size noise (lock `baseline_sha256` into `profiles/reference.toml`);
     - `veriengine logits check [--profile <path.toml> [--tier smoke|standard|custom] | --baseline <ref.logits>] [--baseline-sha256 <hex>] [--candidate <cand.json>] [--kl <budget>] [--batch-invariant]` — evaluates KL/SE/flip-regret against the immutable `.logits` baseline;
     - `veriengine diff [--profile-a <a.toml> | --graph-a <a.json>] (--profile-b <b.toml> | --graph-b <b.json> | --candidate <cand.json>)` — A→`swap_graph`→B 64-byte write-set Span binary search pinpointing the exact first diverging call;
     - `veriengine sandbox [--profile <path.toml> | --graph <path.json>] --candidate <cand.json> [--timeout-secs 30]` — disposable weightless GPU subprocess screening for ELF/ABI/SASS, crash/trap, hang, and `NaN`/`Inf` safety;
     - `veriengine workload --trace <step_trace.jsonl> --out <workload.toml>` — synthesizes weighted benchmark buckets from online JSONL step traces with a `fidelity` self-check;
     - `veriengine bench [--profile <path.toml> | --graph <path.json>] [--workload <workload.toml>] [--candidate <cand.json>...] [--recipe <recipe.toml>] [--export-table <table.json>] [--out-graph <confirmed.json>]` — in-situ GPU benchmark with subprocess sandbox screening, 8x L2 flush, CUPTI timing, exact DP minimal `when` solver, whole-graph `confirm`, and tail `guard`;
     - `veriengine run [--profile <path.toml> | --graph <path.json>] [--candidate <cand.json>] [--export-graph <out.json>]` — single-turn / multi-turn generation, `--dump-logits` / `--dump-call-tensors` for `bringup/align_hf.py`, and `--vericache-*` multi-turn prefix reuse.
   - Optional OpenAI-compatible HTTP/SSE serving (`feature = "serve"`):
     - Load `tokenizer.json` once via `veriengine::serve::TextFrontend::from_dir(&model_dir)` (and attach an optional `veriengine::serve::MediaPreprocessor` via `.with_media_preprocessor(...)` for multimodal `image_url`/`input_audio`/`video_url` content items). Because `TextFrontend` natively implements `veriengine::model::ModelTokenizer`, pass `&*frontend` directly to `veriengine::app::run_cli_args` with zero boilerplate adapter, and extract `frontend.eos_token_ids()` into `ModelRuntimeBundle`.
     - Delegate CLI parsing and Tokio server wiring to `veriengine::serve::{ServeCliDefaults, try_parse_serve_cli_from, run_serve_cli, run_serve_cli_with_scheduler}`. When `--trace-dir <dir>` is passed, `veriengine::serve` automatically writes and flushes both `step_trace.jsonl` and `request_trace.jsonl` on graceful `SIGINT`/`SIGTERM` shutdown.

---

## Companion Optimization Skills

- **Kernel authoring & verification**: `templates/kernel/.agents/skills/kernel/SKILL.md`
- **StepGraph recipes, tiling, multi-lane & PDL**: `templates/step-graph/.agents/skills/step-graph/SKILL.md`
- **Scheduling & VeriCache policies**: `templates/policy/.agents/skills/policy/SKILL.md`

---

## Lessons Learned Reference

Before debugging multi-tier `VeriCache` hydration, NVMe `io_uring` environments, BF16 logits tolerances, Blackwell (`sm_120a`) warp-level block-scaled MMA / `pdl` / `ptxas` / ITS / FP8-overflow / smem-bank-conflict pitfalls, SWA ring-buffer overwrite races, workspace reuse vs `SpanDiff`, CUPTI CUDA Graph attribution, sparse-MoE `when`-tiling crossovers, `PerSeq` checkpoint churn, `pad_lease` slot accounting, `SIGTERM` trace draining, hybrid MTP savepoints / 4096 B VMM frame strides / multimodal sentinel alignment (Lesson 46), online RL weight refresh / `RuntimeController` hot-swap / `batch_invariant` determinism / CUDA 13 CUPTI pruning (Lesson 47), UVA device-mapped `host_weight` / `var_from_zero` conditional workspaces / zero-logits `[tokens]` greedy MTP / opt-in P/D HTTP handoff accounting (Lesson 48), frontier FP8 Sparse-MoE bring-up / `[1, 128]` dynamic activation scaling / chunk-matched `VeriCache` hydration (Lesson 49), cross-warp `block_reduce_sum` shared-memory races across consecutive reductions (Lesson 50), unused reference `Peer` tables requiring P2P VMM import on non-P2P consumer GeForce hosts such as `RTX 5090` (Lesson 51), Tier-A approximate sigmoid math and elided BF16 intermediate casts drifting sparse-MoE routing (Lesson 52), exact libdevice `expf` sequence plus FMA-contraction parity required for Tier-A VK sigmoid kernels (Lesson 53), or scatter completeness verification that must reject missing/overlapping updates (Lesson 54), consult the repository-wide [`lessons.md`](../../../../lessons.md) (indexed by layer).
