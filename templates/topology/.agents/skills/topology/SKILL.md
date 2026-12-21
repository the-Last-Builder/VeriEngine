# VeriEngine Multi-GPU Topology & Disaggregated P/D Guide

This template demonstrates how to configure and verify multi-GPU parallelism (`TP`, `EP`, `CP`, and heterogeneous `PP`) and single-channel `VeriCache` RDMA Prefill/Decode (`P/D`) handoff using only the curated `veriengine` public SDK (`veriengine::app`, `veriengine::step`, `veriengine::weights`, `veriengine::model`, `veriengine::policy`) and `veriengine-testing`.

## Architecture Rules

1. **1-GPU-Per-Process Isolation with Pre-Context NUMA Pinning**:
   - The parent coordinator (`ClusterRunner` / `spawn_gpu_scheduler`) stays pure-CPU with zero CUDA contexts or handles.
   - Each GPU rank runs in an isolated OS worker process (`veriengine-worker` or the CLI binary itself via `try_parse_cli_env()`), pinning CPU affinity to its target GPU's Linux NUMA node before creating any `CudaContext` or `VeriCache` host slab.
2. **Collectives & State Sharding**:
   - All cross-GPU collectives (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `Broadcast`, `Send`, `Recv`) must execute on `lane 0`.
   - `EP` topologies must maintain fixed collective chains (no dynamic collective skipping).
   - Declare sharded persistent states with `StateShardDecl::ByHeads` or `StateShardDecl::ByPosition` so each rank derives disjoint `VeriCache` content keys automatically.
3. **Heterogeneous Pipeline Parallelism (`PP`)**:
   - Supply per-rank `RankStageSpec` overrides via `DistributedTopology::with_rank_stages` and set `with_logits_rank(world_size - 1)`.
   - Upstream stages omit `OutputRole::Logits` (ending in `Send`); downstream stages receiving activations via `Recv` omit `InputRole::TokenIds`.
4. **Whole-Group `< 2.0s` Fault Supervision**:
   - Never call cross-thread `ncclCommAbort` or CUDA Driver APIs from watchdog threads.
   - Worker crashes or step timeouts trigger parent `SIGKILL` + `wait` on all ranks plus dedicated worker lifeline socket `EOF -> _exit(1)`, failing closed and settling live requests with `FatalEngineError` in under 2 seconds.
5. **Single-Channel `VeriCache` RDMA P/D Handoff**:
   - Attach `PdEndpointConfig` and `PdController` to `GpuSchedulerConfig::with_pd`.
   - Call `PdController::connect_peer(remote_addr)` even while both schedulers are idle (handled event-driven via `Scheduler::poll_idle`).
   - Producer registers exports (`register_export`), exports a transport-opaque `PdHandoffToken` (`take_exported_handoff`) only after `Checkpoint::is_published()` and hardware Type-2B Memory Window bind CQEs complete, and supports unilateral hardware `LOCAL_INV` revocation (`revoke_export`).
   - Consumer registers the token (`register_import`) and submits the returned `[prompt_tokens..., first_token]` slice with `token.consumer_history(has_per_seq)`; remote pages and optional `PerSeq` slots hydrate directly through `VeriCache::StageDag` (including partial-tail Copy-On-Import for pure-`Paged` unaligned prompts).

## Verification Commands

- Pure-CPU static & sharding gate: `cargo test -p veriengine-topology-template --lib && cargo test -p veriengine-topology-template --test cpu_gate`
- Live 2-GPU + RoCE v2 hardware gate (inside `script/verify hw`):
  ```bash
  cargo build -p veriengine-runtime --bin veriengine-worker
  cargo test -p veriengine-topology-template --test gpu_topology -- --test-threads=1 --nocapture
  ```

## Indexed Engineering Lessons

- See `lessons.md` **Lesson 44** (NCCL 2.28 blocking-mode capture & teardown, POSIX-FD VMM handles, 2-barrier `cuMulticast*`, pre-fabric artifact admission), **Lesson 45** (1-GPU-per-process lifeline supervision, heterogeneous `PP` arena clamping, struct-key IPC serialization, single-channel RoCE v2 P/D `Drop`/drain/admission lifecycle), **Lesson 46** (multi-rank `WorkerLeaseMeta` sync on `CheckpointLease`/`SealFullPages`/`ForkLease`/`RollbackSpeculativeStep`, raw LE binary framing for `ExecuteStep.buffers` and `WorkerAck::StepDone`, and 4096 B physical VMM frame strides), **Lesson 47** (`RuntimeController` non-blocking two-phase worker weight refresh / `swap_graph`, fail-closed partial-commit split-brain abort, periodic 64-step cluster telemetry refresh, and `VeriCache` / P/D epoch invalidation), and **Lesson 48** (2D orthogonal mesh subgroup bootstrap via `DistributedTopology::from_group_specs` / `group__sub{k}`, opt-in 4-route P/D HTTP handoff `first_token` accounting & `cancel_pending_import`, and zero-logits greedy MTP `[tokens]` `SampledTokens` across cluster workers).
