# Model Package Onboarding Skill

This skill guides standalone model package authoring using the `makos` shared runtime contracts (`makos-pool`, `makos-step`, `makos-contract`, `makos-verify`, `makos-cli`) without reading shared-core internal implementations or coupling production code directly to `makos-cuda` or `vericache`.

---

## Mandatory Engineering Redlines (Read First)

1. **Correctness before speed**: Start with conservative, clean ops (prefer `ExternOp::CublasLtGemm` and simple verified `.cubin` kernels). Defer fusion, `when`-range tiling, and multi-lane tuning to downstream kernel/step optimization.
2. **Pass pure-CPU verification before touching GPU weights**: Every change to `state.rs`, `weights.rs`, or `steps.rs` must first pass `makos_step::verify`, `ProjectedDriver::from_verified`, and pure-CPU `Pool` tests (`<5s`) before loading gigabytes of weights on GPU.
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
├── Cargo.toml                           # [dependencies]: makos-{pool,step,contract,verify,cli}; [dev-dependencies]: makos-cuda & CPU-only vericache
├── src/
│   ├── config.rs                        # Model config JSON parser + Capabilities
│   ├── weights.rs                       # Declarative WeightBind plan + makos_step::write_safetensors
│   ├── state.rs                         # Opaque StateSpec (Paged / PerSeq / Fixed) declarations
│   ├── steps.rs                         # StepBuilder reference StepGraph + dynamic plan_step
│   ├── oracle.rs                        # Optional small exact oracle (included for Toy reference)
│   ├── main.rs                          # Standalone `makos` binary delegating to makos_cli::run_cli_with_bundle
│   └── lib.rs                           # Implements makos_contract::ModelPackage (zero makos-cuda / vericache in src/)
├── tests/
│   ├── cpu_gate.rs                      # Pure-CPU VeriCache PageLedger + Pool integration gate (#![forbid(unsafe_code)])
│   └── gpu_toy.rs                       # Explicit GPU verification suite (#![forbid(unsafe_code)])
├── kernels/
│   ├── *.cu                             # Minimal device kernels compiled for exact target_sm
│   └── build_kernels.sh                 # Builds .cubin / .so (.nv_fatbin) + SHA-256 manifest
├── profiles/
│   ├── reference.toml                   # Conservative reference profile + frozen baseline Parquet sha256
│   └── optimized.toml                   # Active optimization profile (initially tracks reference)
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
| Toy GPU gate (`eager` == `CUDA Graph`, `load_over` 0-disk-read hot swap, `VeriCache` 1-hop H2D SHA-256 roundtrip) | `cargo test --test gpu_toy -- --nocapture` | `10–30s` |

---

## Implementing `ModelPackage`

1. **`config.rs`**: Parse model configuration and return explicit `Capabilities` (unsupported features such as non-greedy sampling or `logit_mask` are rejected cleanly upstream).
2. **`state.rs`**: Register opaque byte sizes via `StateSpec::Paged`, `StateSpec::PerSeq`, or `StateSpec::Fixed`. All `Paged` states share a uniform `tokens_per_page` and are automatically packed into one Page-First merged VMM frame pool (128 B plane alignment, 4096 B frame stride, strict 1 logical page = 1 `VeriCache` frame). If the model declares any `PerSeq` state, checkpoints may only be reused at exact `History::Boundary` token positions.
3. **`weights.rs`**: Map HuggingFace `.safetensors` tensors with `WeightBind` and use pure-CPU helpers from `makos_step` (`SafetensorsDir`, `write_safetensors`, `RankAssignment`, `resolve_weight_bind`, `sha256_hex`). Use `BufferKind::Source` + `ProgramKind::Derive` for load-time weight transforms (temporary `Source` buffers are freed immediately after `Derive`) and `ProgramKind::Once` for GPU-initialized constant tables. Keep `Derive`/`Once` kernels in a dedicated init module separate from step kernels so step-kernel rebuilds remain `load_over`-compatible.
4. **`steps.rs`**: Build `StepGraph` via `StepBuilder` with semantic `InputRole`, `OutputRole`, and `BatchRole` annotations so `ProjectedDriver::from_verified` requires zero hardcoded names. Bind paged planes via `CallArg::State { name, byte_offset }` (where `byte_offset` offsets within the plane's merged frame slice and kernels index frames by `page_id * frame_stride`). Keep dynamic control flow inside `plan_step`, and prefer `Engine::stage_input_handle` / `Engine::stage_input` for zero-stall async input staging ahead of `Engine::enqueue`.
5. **Hot Reload (`load_over`), Session Interlocks & Unified `VeriCache` Ledger**: Keep resident `Weight`, `StateDecl`, and init (`Derive`/`Once`) declarations unchanged across kernel/step optimizations so `Engine::load_over` swaps kernels at step boundaries with identical weight device pointers and zero disk reads. In GPU integration tests (`tests/gpu_*.rs`), open `VeriCache` sessions directly over the permanent VMM paged pool via `ResidentResources::with_cache_session(ResidentCacheConfig, ...)`, register compute streams via `ResidentCacheSession::register_engine_compute_stream(&engine)`, record read watermarks via `ResidentCacheSession::record_engine_compute_sync`, synchronize turn/verification boundaries via `Engine::synchronize_compute`, cascade-evict and wipe VMM safely via `ResidentCacheSession::evict_all_cold_pages_and_wipe_vmm`, execute `CopyPlan` transitions asynchronously via `Engine::apply_copy_plan_async`, and use `Engine::refresh_weights_in_place` for RL weight updates on models with `Derive` weights. Keep `VeriCache` CPU integration tests in `tests/cpu_gate.rs` (with `#![forbid(unsafe_code)]`) so `src/` stays 100% free of `makos-cuda` and direct `vericache` operations.
6. **Frontend-Free Verification CLI (`makos`)**: Declare `[[bin]] name = "makos"` (`src/main.rs`) delegating to `makos_cli::run_cli_with_bundle` (implementing `makos_cli::ModelTokenizer`) so every standalone model package exposes the same `makos` binary and four unified commands (`stderr` progress, `stdout` facts + `PASS`/`FAIL`/`INCONCLUSIVE`, `--json`):
   - `makos run` — single-turn / multi-turn generation, `--dump-logits` / `--dump-call-tensors` for `bringup/align_hf.py`, and `--vericache-dram-frames` / `--vericache-nvme-dir` multi-turn prefix reuse;
   - `makos record --corpus smoke|standard --out <ref.parquet>` — records frozen Apache Parquet baselines with self-calibrated batch-size `noise`; lock the reported `baseline_sha256` into `profiles/reference.toml`;
   - `makos test --baseline <ref.parquet> [--baseline-sha256 <hex>] [--candidate <cand.json>] [--kl <budget>] [--batch-invariant]` — evaluates candidate KL/SE/flip-regret against the immutable baseline;
   - `makos diff --graph-b <cand.json> | --candidate <cand.json>` — performs A→`load_over`→B 64-byte write-set Span binary search to pinpoint the exact first diverging call.

---

## Lessons Learned Reference

Before debugging multi-tier `VeriCache` hydration, NVMe `io_uring` environments, or BF16 logits tolerances, consult the repository-wide [`lessons.md`](../../../../lessons.md).

