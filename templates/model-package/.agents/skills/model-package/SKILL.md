# Model Package Onboarding Skill

This skill guides standalone model package authoring using the `makos` shared runtime contracts (`makos-pool`, `makos-step`, `makos-contract`, `makos-runtime`, `makos-verify`, `makos-cli`, and optional `makos-serve`) without reading shared-core internal implementations or coupling production code directly to `makos-cuda` or `vericache`.

---

## Mandatory Engineering Redlines (Read First)

1. **Correctness before speed**: Start with conservative, clean ops (prefer `ExternOp::CublasLtGemm` and simple verified `.cubin` kernels). Defer fusion, `when`-range tiling, and multi-lane tuning to downstream kernel/step optimization.
2. **Pass pure-CPU verification before touching GPU weights**: Every change to `state.rs`, `weights.rs`, or `steps.rs` must first pass `makos_step::verify`, `GraphRoleBindings::from_verified`, and pure-CPU `Pool` tests (`<5s`) before loading gigabytes of weights on GPU.
3. **Verify numerical alignment before freezing any baseline**: Run exact oracle or HuggingFace PyTorch Eager GPU parity checks before recording any reference logits baseline.
4. **Never mutate a frozen reference baseline**: Once recorded, lock the reference baseline SHA-256 in `profiles/reference.toml`.
5. **Respect multi-GPU anti-rework constraints from day one**:
   - Declare all persistent state strictly through `StateSpec` (`Paged` / `PerSeq` / `Fixed`) so `makos-cuda` allocates permanent fixed-address CUDA VMM pools;
   - Use group-sharded `WeightBind` (`Tensor { shard }`, `Concat`, `Interleave`, `ByGroup`) directly against HuggingFace `.safetensors` directories with zero offline weight conversion;
   - Keep every `StepGraph` 100% pure GPU (compute host-side metadata in `ModelPackage::plan_step` before calling `Engine::enqueue` / `Engine::synchronize`);
   - Tag every compiled `.cubin` / `.nv_fatbin` artifact with its exact `target_sm` (never deploy `sm_100a`-only binaries onto `sm_120`).

---

## Standard Package Layout

```text
my-model-sm120/
├── Cargo.toml                           # [dependencies]: makos-{pool,step,contract,runtime,verify,cli} (+ optional makos-serve); [dev-dependencies]: makos-cuda & CPU-only vericache
├── src/
│   ├── config.rs                        # Model config JSON parser + Capabilities
│   ├── weights.rs                       # Declarative WeightBind plan + makos_step::write_safetensors
│   ├── state.rs                         # Opaque StateSpec (Paged / PerSeq / Fixed) declarations
│   ├── steps.rs                         # OpManifest + StepBuilder reference StepGraph + dynamic plan_step
│   ├── oracle.rs                        # Optional small exact oracle (included for Toy reference)
│   ├── main.rs                          # Standalone `makos` binary (3-stage: try_parse_cli_env -> pure-CPU verify -> ModelRuntimeBundle)
│   └── lib.rs                           # Implements makos_contract::ModelPackage including package_id() (zero makos-cuda / vericache in src/)
├── tests/
│   ├── cpu_gate.rs                      # Pure-CPU VeriCache + Pool integration gate (#![forbid(unsafe_code)])
│   └── gpu_toy.rs                       # Explicit GPU verification suite (#![forbid(unsafe_code)])
├── kernels/
│   ├── *.cu                             # Minimal device kernels compiled for exact target_sm
│   ├── ops.toml                         # Declarative OpManifest (op interfaces & launch ABIs; TOML or JSON)
│   └── build_kernels.sh                 # Builds .cubin / .so (.nv_fatbin) + SHA-256 manifest
├── profiles/
│   ├── reference.toml                   # Root anchor profile (`kind = "reference"`, `package`, `target_sm`, optional frozen `[baselines.*]` with mandatory `sha256`)
│   └── optimized.toml                   # Candidate profile (`kind = "optimized"`, `inherits = "reference.toml"`, optional offline `graph` & `graph_digest`)
└── bringup/
    ├── align_hf.py                      # Official HF PyTorch Eager (GPU) per-layer & logits alignment
    └── pre_commit_gate.sh               # Automated fmt, clippy, audit-package.sh, CPU gates & optional GPU gate
```

---

## Expected Time Budgets

| Stage | Command | Typical Duration |
|---|---|---|
| Pure-CPU static verification, role projection, `SimScheduler`, `VeriCache` `Pool` gate & redline audit | `bringup/pre_commit_gate.sh` (`cargo test --lib && cargo test --test cpu_gate` + `audit-package.sh`) | `< 5s` |
| Kernel compilation for active GPU `target_sm` | `kernels/build_kernels.sh <target_sm>` | `5–15s` |
| Toy GPU gate (`eager` == `CUDA Graph`, `swap_graph` 0-disk-read hot swap, `VeriCache` 1-hop H2D SHA-256 roundtrip) | `cargo test --test gpu_toy -- --nocapture` | `10–30s` |

---

## Implementing `ModelPackage`

1. **`lib.rs` (`package_id`) & `config.rs`**: Return `env!("CARGO_PKG_NAME")` from `ModelPackage::package_id(&self)` so every `profiles/*.toml` manifest is statically bound to its owning package. Parse model configuration, validate all compiled kernel dimension/alignment bounds inside `validate()`, and return truthful `Capabilities` (set `supports_logprobs` / `supports_logit_mask` to `false` unless end-to-end supported, set `requires_turn_boundaries = true` when declaring any `PerSeq` state, and set `tool_parser_hint` when the model uses a registered upstream tool parser).
2. **`state.rs`**: Register opaque byte sizes via `StateSpec::Paged`, `StateSpec::PerSeq`, or `StateSpec::Fixed`. All `Paged` states share a uniform `tokens_per_page` and are automatically packed into one Page-First merged VMM frame pool (`PAGED_ARENA`: 128 B plane alignment, 4096 B frame stride, strict 1 logical page = 1 `VeriCache` frame). All `PerSeq` states are likewise packed into one merged VMM frame pool (`PER_SEQ_ARENA`: 128 B plane alignment, 4096 B frame stride, slot `0` permanently reserved for `NULL_SLOT_ID = 0`, 1 logical slot = 1 `VeriCache` frame, so kernels index slots by `slot_id * per_seq_frame_stride`). If the model declares any `PerSeq` state, checkpoints may only be reused at exact `History::Boundary` token positions.
3. **`weights.rs`**: Map HuggingFace `.safetensors` tensors with `WeightBind` and use pure-CPU helpers from `makos_step` (`SafetensorsDir`, `write_safetensors`, `RankAssignment`, `resolve_weight_bind`, `sha256_hex`). Use `BufferKind::Source` + `ProgramKind::Derive` for load-time weight transforms (temporary `Source` buffers are freed immediately after `Derive`) and `ProgramKind::Once` for GPU-initialized constant tables. Keep `Derive`/`Once` kernels in a dedicated init module separate from step kernels so step-kernel rebuilds remain `swap_graph`-compatible.
4. **`steps.rs` & `kernels/ops.toml`**: Declare static op interfaces and launch ABIs in `kernels/ops.toml` (or `.json`), embedded via `include_str!("../kernels/ops.toml")` and materialized in one pass via `makos_step::parse_op_manifest_toml` / `parse_op_manifest_json` + `ManifestBindings` (keeping module `sha256` and `target_sm` decoupled in the kernel bundle). Assemble model topology (buffers, states, loops, and conditional branches) with `StepBuilder` (`input_buf`, `output_buf`, `workspace`, `weight_bound`, `weight_derived`, `source_buf`, `load_manifest`, `derive_program`, `once_program`, `step_program`), `ProgramBuilder`, and `CallBuilder`, tagging semantic `InputRole`, `OutputRole`, and `BatchRole` annotations so `GraphRoleBindings::from_verified` requires zero hardcoded names. Pre-build and cache the reference `StepGraph` inside `ModelPackage::try_new` so `build_reference_graphs(&self)` stays infallible without `.unwrap()`. Bind paged planes via `CallBuilder::state` / `state_at` (`CallArg::State { name, byte_offset }`, where `byte_offset` offsets within the plane's merged frame slice and kernels index frames by `page_id * frame_stride`). Keep dynamic control flow inside `plan_step`, and prefer `Engine::stage_input_handle` / `Engine::stage_input` for zero-stall async input staging ahead of `Engine::enqueue`.
5. **Hot Reload (`swap_graph`), Session Interlocks & Unified `VeriCache` Runtime**: Keep resident `Weight`, `StateDecl`, and init (`Derive`/`Once`) declarations unchanged across kernel/step optimizations so `Engine::swap_graph` swaps kernels at step boundaries with identical weight device pointers and zero disk reads. In GPU integration tests (`tests/gpu_*.rs`), open `VeriCache` sessions directly over the permanent VMM `PAGED_ARENA` and `PER_SEQ_ARENA` pools via `ResidentResources::with_cache_session(ResidentCacheConfig, ...)` (or `with_managed_cache_session` for custom `EvictionPolicy`/`TieringPolicy`/`PeerLocator`/`InboundPeerPolicy` injection), pass `session.cache_mut()` directly to `makos_pool::Pool`, use `makos_runtime::{step_reclaim_capacity, prepare_gpu_capacity, ensure_nvme_staging_slot, evict_all_cold_pages_and_wipe_vmm}` (or low-level `ResidentCacheSession::{poll, try_ensure_capacity, reclaim_retired_blocks, wipe_vmm_when_gpu_empty}`) for policy-driven capacity management and safe VMM wiping, register compute streams via `ResidentCacheSession::register_engine_compute_stream(&engine)`, record read watermarks via `ResidentCacheSession::record_engine_compute_sync`, synchronize turn/verification boundaries via `Engine::synchronize_compute`, execute `CopyPlan` transitions asynchronously via `Engine::apply_copy_plan_async`, and use `Engine::refresh_weights_in_place` for RL weight updates on models with `Derive` weights. Keep `VeriCache` CPU integration tests in `tests/cpu_gate.rs` (with `#![forbid(unsafe_code)]`) so `src/` stays 100% free of `makos-cuda` and direct `vericache` operations.
6. **Static Profile Manifests (`profiles/*.toml`) & Frontend-Free Verification CLI (`makos`)**:
   - Author pure static TOML manifests validated by `makos_step::resolve_profile`:
     - Root `profiles/reference.toml`: requires `name`, `kind = "reference"`, `package = env!("CARGO_PKG_NAME")`, and `target_sm`; forbids `inherits` and `gates.kl_budget`; optionally declares frozen `[baselines.<tier>]` (`tier` in `{smoke, standard, custom}`) with both `path` (relative to the `.toml` directory) and mandatory lowercase 64-hex `sha256`.
     - Child `profiles/optimized.toml` / `profiles/batch_invariant.toml`: requires `inherits` resolving directly or transitively to a `reference` root; forbids `[baselines.*]`; optionally specifies an offline materialized `graph = "../graphs/*.json"` and `graph_digest` (matching `VerifiedStepGraph::digest_hex()`), plus `[gates]` (`batch_invariant`, `kl_budget`).
   - Declare `[[bin]] name = "makos"` (`src/main.rs`) using the three-stage entrypoint without adding a direct `clap` dependency:
     1. Parse argv first via `makos::app::try_parse_cli_env()` (or `try_parse_cli_from`) so `--help` and usage errors exit immediately with zero disk I/O.
     2. Short-circuit weightless subcommands (`verify`, `workload`, `recipe`, `sandbox`, hidden `sandbox-worker`) via `makos::app::is_weightless_command` + `makos::app::run_weightless_with_package` without reading tokenizers or safetensors weights.
     3. Assemble `makos::app::ModelRuntimeBundle` (carrying only `vocab_size` and `eos_token_ids`, decoupled from offline tokenizers) alongside an offline `makos::app::ModelTokenizer` and call `makos::app::run_cli_args(&bundle, &tokenizer, &cli_args)` for GPU subcommands.
   - Nine unified CLI commands (`stderr` progress, `stdout` facts + `PASS`/`FAIL`/`INCONCLUSIVE`, `--json`, `--report-out`):
     - `makos verify [--profile <path.toml> | --graph <path.json>] [--candidate <cand.json>] [--recipe <recipe.toml>] [--kernel-index <idx.toml> [--blobs-dir <dir>]] [--check-artifacts] [--check-baselines]` — 100% pure-CPU static profile/graph/recipe/kernel_index verification, driver role projection, `StateSpec` consistency check, pool layout validation, and optional artifact/baseline SHA-256 verification;
     - `makos run [--profile <path.toml> | --graph <path.json>] [--candidate <cand.json>] [--export-graph <out.json>]` — single-turn / multi-turn generation, `--dump-logits` / `--dump-call-tensors` for `bringup/align_hf.py`, and `--vericache-dram-frames` / `--vericache-per-seq-dram-frames` / `--vericache-nvme-dir` / `--vericache-per-seq-nvme-frames` multi-turn prefix reuse;
     - `makos record [--profile <ref.toml>] --corpus smoke|standard --out <ref.parquet>` — records frozen Apache Parquet baselines with self-calibrated batch-size `noise` (refuses non-`reference` profiles and already-frozen tiers); lock the reported `baseline_sha256` into `profiles/reference.toml`;
     - `makos test [--profile <path.toml> [--tier smoke|standard|custom] | --baseline <ref.parquet>] [--baseline-sha256 <hex>] [--candidate <cand.json>] [--kl <budget>] [--batch-invariant]` — evaluates candidate KL/SE/flip-regret against the immutable baseline, inheriting profile gates;
     - `makos diff [--profile-a <a.toml> | --graph-a <a.json>] (--profile-b <b.toml> | --graph-b <b.json> | --candidate <cand.json>)` — performs A→`swap_graph`→B 64-byte write-set Span binary search to pinpoint the exact first diverging call;
     - `makos workload --trace <step_trace.parquet> --out <workload.toml>` — synthesizes weighted benchmark buckets from online step traces and runs a `fidelity` self-check;
     - `makos recipe [--profile <path.toml> | --graph <path.json>] --recipe <recipe.toml> [--out <compiled.json>]` — compiles declarative `StepRecipe` transforms (`replace_op`, `tile_when`, `fuse_pattern`, `parallel_lanes`, `set_pdl`) on CPU and verifies `swap_graph` compatibility;
     - `makos sandbox [--profile <path.toml> | --graph <path.json>] --candidate <cand.json> [--timeout-secs 30]` — screens untrusted candidate kernels inside a disposable weightless GPU subprocess for ELF/ABI/SASS, crash/trap, hang, and `NaN`/`Inf` safety;
     - `makos bench [--profile <path.toml> | --graph <path.json>] [--workload <workload.toml>] [--candidate <cand.json>...] [--recipe <recipe.toml>] [--export-table <table.json>] [--out-graph <confirmed.json>]` — in-situ GPU benchmark with subprocess sandbox pre-screening, independent real prefixes, 8x L2 cache flush, CUPTI kernel timing, baseline noise self-calibration, exact DP minimal `when`-interval solver, greedy whole-graph `confirm`, full-range tail `guard`, and CUPTI bottleneck/ROI analysis.

   - Optional OpenAI-compatible HTTP/SSE serving (`makos serve`):
     - When exposing `serve`, load `tokenizer.json` once via `TextFrontend::from_dir(&model_dir)` (reusing `TextFrontend::render_contract_chat` when bridging `ModelTokenizer` so offline CLI and online `serve` share identical Jinja chat templates, and extracting `eos_token_ids` into `makos::app::ModelRuntimeBundle`), and delegate CLI parsing and Tokio server wiring to `makos::serve::{ServeCliDefaults, StepTraceSinkFactory, RequestTraceSinkFactory, try_parse_serve_cli_from, run_serve_cli, run_serve_cli_with_scheduler}` (which supports `--profile` / `--graph` runtime overrides, `--vericache-per-seq-{dram,nvme}-frames`, `--single-token-buckets`, and graceful `SIGINT`/`SIGTERM` draining + trace flushing). If a `Step` program declares `OutputRole::SampledTokens` (`u32`/`i32`), greedy steps automatically read compact token IDs instead of full vocabulary logits.
     - Verify `conc=1` greedy parity against `makos-cli`, `conc=4` concurrent zero-crosstalk across **distinct** prompts, client mid-stream disconnect cleanup, `--trace-dir` overhead `< 1%`, and `VeriCache` `History::Boundary` prefix caching when `PerSeq` states are present.

---

## Companion Optimization Skills

- **Kernel authoring & mining**: `templates/kernel/.agents/skills/kernel/SKILL.md`
- **StepGraph recipes, tiling, multi-lane & PDL**: `templates/step-graph/.agents/skills/step-graph/SKILL.md`
- **Scheduling & VeriCache policies**: `templates/policy/.agents/skills/policy/SKILL.md`

---

## Lessons Learned Reference

Before debugging multi-tier `VeriCache` hydration, NVMe `io_uring` environments, BF16 logits tolerances, Blackwell (`sm_120a`) warp-level block-scaled MMA / `pdl` / `ptxas` / ITS / FP8-overflow / smem-bank-conflict pitfalls, SWA ring-buffer overwrite races, workspace reuse vs `SpanDiff`, CUPTI CUDA Graph attribution, sparse-MoE `when`-tiling crossovers, `PerSeq` checkpoint churn, `pad_lease` slot accounting, or `SIGTERM` Parquet draining, consult the repository-wide [`lessons.md`](../../../../lessons.md) (indexed by layer).

