---
name: policy
description: Pure-CPU Sans-IO Scheduler<B: ExecutionBackend> authoring, custom hot-reloadable params.toml schemas, seeded property testing, and calibrated trace replay simulation.
---

# Scheduling & Cache Policy Skill (`templates/policy/`)

**Read these compiler-verified role-scoped API headers first** (start at `veriengine/sdk/api/INDEX.md`):
- Policy contract (`src/`): `veriengine/sdk/api/policy.rs` (`veriengine::policy`, `veriengine::model`, `veriengine::step`)
- Simulation & property test harness (`tests/`): `veriengine/testing/api/sim.rs` (`veriengine_testing::sim`)

## 1. Scope & Allowed Paths

Operate strictly within a policy workspace (`templates/policy/` or a downstream policy crate adhering to the `policy-template` tier). Production `[dependencies]` are limited strictly to pure-CPU default `veriengine` (`default = []`; plus `serde` / `toml`), and `[dev-dependencies]` use pure-CPU default `veriengine-testing` (`default = []`) — zero CUDA, zero wall-clock time (`SystemTime`/`Instant`), zero `HashMap`/`HashSet`, zero unseeded randomness, and zero direct `VeriCache` or `Pool` calls. The exact same generic `Scheduler<B: ExecutionBackend>` implementation runs identically on live GPUs (`veriengine::serve::run_serve_cli_with_scheduler` over `GpuBackend`) and in pure-CPU calibrated simulation (`veriengine_testing::sim` over `SimBackend`).

## 2. Sans-IO `Scheduler<B: ExecutionBackend>` & Custom `params.toml`

1. Implement a generic scheduler struct `MyScheduler<B: ExecutionBackend>` implementing `veriengine::policy::Scheduler` alongside a lifetime-free `veriengine::policy::SchedulerFactory`:
   - Full lossless access to raw `QueuedRequest`s (`prompt_tokens`, `media_spans`, `custom_inputs`, `History::Boundary`, `tenant_id`, `abort`), `BackendInfo` (including `graph_buckets` and `capabilities.{max_speculative_tokens, supported_modalities}`), per-page `PrefixProbe` tier distributions (`HotGpu`, `HostDram`, `LocalNvme`, `Remote`), and all state-pool lifecycle primitives (`lease_cold`, `hydrate_prefix`, `grow_lease`, `fork_lease`, `seal_full_pages`, `checkpoint_lease`, `release_lease`, `begin_speculative_step`, `commit_speculative_step`, `rollback_speculative_step`, `is_pd_export_active`, `evict_cold`, `poll_cache`).
   - Request arrival telemetry (`request_trace.jsonl`) is captured automatically by the runtime's `SchedulerLoop` — schedulers never need to record request arrival events manually.
   - Copy or directly edit `StarterScheduler<B>` (`src/lib.rs`) to introduce radix prefix trees, custom admission priorities, dynamic `grow_lease` + preemption, or speculative batching with zero information truncation.
2. Define your own TOML parameter schema (e.g., `StarterParams` in `src/lib.rs` paired with `src/params.toml`):
   - `ExecutionBackend::poll_params_toml(&mut self) -> Option<String>` delivers raw `params.toml` text at startup and step boundaries.
   - Parse and validate strictly (`#[serde(deny_unknown_fields)]`): fail fast if startup TOML is invalid, and reject invalid step-boundary updates atomically while preserving the previous valid parameters.
   - If you only need parameter tuning without changing scheduling logic, pass `--policy-params params.toml` directly to `BaselineScheduler`.

## 3. Pure-CPU Simulation & Verification Workflow

1. **Calibrate Inputs** (from hardware `veriengine bench` + online `veriengine serve --trace-dir`):
   - `BenchLatencyTable` JSON exported via `veriengine bench --export-table bench_table.json`
   - `AnonymizedRequestEvent` JSONL recorded automatically at `<trace-dir>/request_trace.jsonl`
   - `VeriCacheCurve` DRAM/NVMe measured throughput & overhead
2. **Run Property & Replay Gate** (budget: <= 60 s on CPU):
   `./checks/pre_commit_gate.sh` (or `cargo test -p veriengine-policy-template`)
   - `tests/property_tests.rs`: invokes `veriengine_testing::sim::run_scheduler_property_suite` over tight hybrid `Paged + PerSeq` pools, multi-tenant arrivals, `History::Boundary` checkpoints, and mid-flight client aborts, with automatic minimal counterexample shrinking on failure.
   - `tests/replay_trace.rs`: invokes `veriengine_testing::sim::run_trace_replay` for A/B latency, throughput, DRAM hit-rate, and zero-leak regression checks against `veriengine::policy::BaselineSchedulerFactory`.
3. **Deploy**: Pass `--policy-params src/params.toml` to `veriengine serve` for default tuning, or inject your `SchedulerFactory` into `veriengine::serve::run_serve_cli_with_scheduler`.

## 4. Five Non-Negotiable Engineering Rules

1. **Strict determinism**: NEVER use `HashMap`/`HashSet`, `SystemTime`/`Instant`, or unseeded randomness (`fastrand` must stay `default-features = false`). Drive all aging and anti-starvation heuristics solely from logical steps (`enqueued_step` vs `logical_step`) and `StepExecOutput.step_us`.
2. **Respect `Denied::Busy` recovery order**: always follow `poll_cache()` -> `evict_cold(...)` -> `poll_cache()` -> re-run `probe_prefix(...)` before retrying admission. Never reuse stale prefix probes captured prior to eviction, and never drop active sequences on transient pool pressure.
3. **Honor `StateCheckpoint::is_published()` & `PerSeq` turn boundaries**: never assume a checkpoint is reusable across nodes until publication completes, and cap prompt chunks at aligned `History::Boundary` lengths so recurrent snapshots land on exact boundaries.
4. **Never touch `VeriCache` or `Pool` directly**: drive all pool and cache operations exclusively through `veriengine::policy::ExecutionBackend`, and run offline verification exclusively through `veriengine_testing::sim` in `[dev-dependencies]`.
5. **Check `lessons.md` before debugging**: consult the **Policy** section of the repository root `lessons.md` (including Lessons 1, 4, 10, 15, 46, and 47 covering LRU hydration ordering, cascade eviction pinning, shape-bucketing `NULL_SLOT_ID = 0` isolation, avoiding mid-generation `PerSeq` checkpoint thrashing on large recurrent slots, hybrid MTP `PerSeq` speculative savepoint rollback + P/D `K=0` suppression, and honoring `ExecutionBackend::is_draining()` + `has_pending_backend_work()` so online weight refresh and graph hot-swap drain cleanly without deadlocking).
