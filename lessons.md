# Engineering Lessons Learned

Permanent record of real GPU driver bugs, numerical discrepancies, multi-tier cache pathologies, and state-machine counterexamples resolved in this repository, following **Symptom → Root Cause → Permanent Rule + Regression Gate**.

## Layer Index

| Layer | Relevant Lessons | Skill Reference |
|---|---|---|
| **Kernel** | Lessons 6, 7, 9, 11, 12, 13, 14 | `templates/kernel/.agents/skills/kernel/SKILL.md` |
| **StepGraph** | Lessons 3, 5, 8, 9, 11, 15, 16 | `templates/step-graph/.agents/skills/step-graph/SKILL.md` |
| **Model Package** | Lessons 1, 2, 3, 5, 6, 7, 14, 15 | `templates/model-package/.agents/skills/model-package/SKILL.md` |
| **Policy** | Lessons 1, 4, 10, 15 | `templates/policy/.agents/skills/policy/SKILL.md` |

---

## 1. Multi-Tier `VeriCache` Hydration Sequential-Scan LRU Thrashing

- **Symptom**: During multi-turn prefix rehydration with `LocalDram` + `LocalNvme` cascade spill (`dram_frames < total_published_pages`), Turn 2 hydrated 100% of shared prefix pages from `LocalNvme` (`dram_hits = 0`, `nvme_hits = 19`) even when 8+ shared prefix pages were resident in `LocalDram` before Turn 2 began.
- **Root Cause**: Hydrating prefix pages in ascending logical page order (`0..N`) fights LRU cascade tiering: because Turn 1 published pages `0..N` in order, the oldest pages (`0..M`) spilled to `LocalNvme` while newer pages (`M..N`) stayed hot in `LocalDram`. Promoting `0..M` first pulled each NVMe page into `LocalDram` and evicted the still-unread hot `LocalDram` pages (`M..N`) to `LocalNvme` right before the loop reached them.
- **Permanent Rule**: Before calling `PageLedger::promote_to_hot` across a multi-page prefix in `Pool::hydrate_from_ledger` (`makos/pool/src/pool.rs`), batch-probe local tier residency with `PageLedger::probe_local` and schedule hot local tiers first (`LocalGpu` → `LocalDram` → `LocalNvme`/remote), then scatter the promoted `PageLease` handles back into logical prefix order.
- **Regression Gate**: Pure-CPU promotion-order unit test in `makos/pool/src/pool.rs` (`hydrate_promotes_hot_tiers_first_and_zeros_fresh_per_seq_slot`) AND live GPU multi-turn `VeriCache` DRAM + Local NVMe cascade spill parity test in `templates/model-package/tests/gpu_toy.rs` asserting both `dram_hit_pages > 0` and `nvme_hit_pages > 0` alongside exact output-token equality and tight logits parity against cold GPU recomputation.

## 2. Cloud Docker Seccomp Blocking `io_uring_setup` (`EPERM`) for Local NVMe Tiering

- **Symptom**: Running `VeriCache` Local NVMe tiering inside standard cloud Docker containers fails with `EPERM (errno = 1)` on `SYS_io_uring_setup`, even when `O_DIRECT` file opens succeed.
- **Root Cause**: Default cloud Docker seccomp profiles disallow the `io_uring_setup` syscall, whereas `VeriCache` Local NVMe storage requires Linux `io_uring` + `O_DIRECT`.
- **Permanent Rule**: Never weaken or bypass container seccomp boundaries. Probe `SYS_io_uring_setup` early during environment bootstrap; execute Local NVMe `VeriCache` hardware gates on hosts or KVM VM instances whose kernel permits `io_uring_setup` natively (for example, Vast.AI `vms_enabled=true` KVM templates or local `script/dev gpu`).
- **Regression Gate**: Bootstrap environment probe checking both `SYS_io_uring_setup` and `O_DIRECT` before executing NVMe cascade spill tests.

## 3. BF16 Logits Alignment Under Different Batch/Prefill GEMM `M` Dimensions

- **Symptom**: Rehydrated multi-turn suffix execution (`M = suffix_tokens`) vs cold full-prompt recomputation (`M = full_prompt_tokens`) and `makos` vs HuggingFace PyTorch eager BF16 both produce identical greedy output tokens and top-5 rankings with `KL < 3e-6` and `cosine > 0.9998`, yet elementwise `max_abs` across 151,936 logits can reach `~0.4–0.5` in BF16.
- **Root Cause**: cuBLASLt selects different Tensor Core tile/K-reduction schedules across different matrix `M` dimensions (`M_suffix` vs `M_full`), introducing standard BF16 rounding differences amplified by high-norm vocabulary projections.
- **Permanent Rule**: Gate BF16 end-to-end parity using distribution-level metrics (`KL` divergence, cosine similarity, top-1 / output-token exact equality, and self-calibrated batch-size `noise` thresholds) rather than tight raw elementwise `max_abs` bounds across mismatched `M` shapes.
- **Regression Gate**: `bringup/align_hf.py` (per-layer cosine + logits cosine/KL/top-1) and `makos-verify` self-calibrated `e2e-logits` evaluation.

## 4. `VeriCache` Promotion Source-Frame Clobber Under Tight Cascade Eviction & Deferred Lease Exhaustion

- **Symptom**: Promoting a Host DRAM frame into a full GPU VRAM tier under `CascadeTiering` could silently copy evicted GPU victim bytes instead of the target key's bytes when `dram_frames` was tight; separately, repeated pin/drop cycles on a frame with unretired multi-stream read watermarks could exhaust `max_leases`.
- **Root Cause**: `ensure_tier_space(TierKind::GpuVram)` ran before protecting the source `dram_frame`, allowing GPU-to-DRAM cascade demotion (or `kick_async_spills`) to select and overwrite that exact `dram_frame` prior to the H2D copy; meanwhile `deferred_lease_releases` pushed a fresh `ReadLeaseHandle` per pin/drop cycle without reusing an existing deferred handle on the same frame.
- **Permanent Rule**: Pin `dram_frame` transiently (checked by both `ensure_tier_space` eviction candidates and `kick_async_spills`) across GPU allocation and verify `frame_matches_key_tier` before `copy_hop_internal`; store deferred frame leases in a frame-indexed map (`BTreeMap<u32, ActiveLease>`) so re-pinning reuses the single existing handle; always reserve `+ 128` (+ `+ 64` for NVMe QD=64 spills) lease headroom above `hbm_frames + dram_frames`.
- **Regression Gate**: `cpu_page_ledger_repeated_deferred_pin_drop_reuses_single_lease` (`vericache/api/src/page_ledger.rs`) and live GPU `gpu_page_ledger_promote_pins_dram_frame_under_tight_cascade_eviction` (`vericache/api/tests/page_ledger_gpu.rs`).

## 5. Degenerate Zero-Noise Self-Calibration (`bs=4` vs `bs=2`) and Single-Token Step `batch_invariant` Coverage

- **Symptom**: Self-calibrating a cuBLASLt model with `record_batch_size=4` vs `noise_batch_size=2` produced `noise_mean == 0.0` (identical decode GEMM tiles on both `M=4` and `M=2`), collapsing the default KL pass threshold to `0.0`; simultaneously, a prefill-only `evaluate_batch_invariant` check reported `PASS` on a cuBLASLt model whose single-token decode path (`M=1` vs `M=4`) diverged by 1 ULP (`5.96e-8` in F32).
- **Root Cause**: cuBLASLt often selects the same tiled kernel for small `M > 1` (`M=2` vs `M=4`) while switching heuristics at `M=1` (GEMV vs GEMM); comparing only prompt ingestion missed single-token autoregressive step divergence entirely.
- **Permanent Rule**: Default `RecordSampling::noise_batch_size` and `makos record --noise-batch-size` to `1` (comparing `bs=4` vs `bs=1`), warn loudly when `noise_mean == 0.0` across distinct batch sizes, and verify both prompt ingestion and single-token autoregressive steps in `evaluate_batch_invariant` over length-interleaved batches.
- **Regression Gate**: `identical_logits_yield_exact_zero_kl_and_localized_outlier_always_fails` (`makos/verify/src/e2e_logits.rs`) and `toy_verify_record_test_and_64b_span_diff_pinpoints_tampered_call` (`templates/model-package/tests/gpu_toy.rs`).

## 6. Blackwell (`sm_120a`) Warp-Level Block-Scaled MMA Register & Scale-Factor Mapping

- **Symptom**: Datacenter Blackwell `tcgen05` / 2-CTA block-scaled MMA instructions (`sm_100a`) are unsupported on RTX PRO 6000 Workstation Blackwell (`sm_120`), and compiling warp-level block-scaled PTX (`mma.sync.aligned.kind::mxf4nvf4.block_scale` / `kind::mxf8f6f4.block_scale`) with plain `-arch=sm_120` rejects architecture-accelerated instructions.
- **Root Cause**: Consumer/workstation Blackwell (`sm_120a`) exposes warp-level `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (NVFP4 `e2m1` with `ue4m3` scales) and `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` (MXFP8 `e4m3` with `ue8m0` scales), where `sfa` row mapping is `group + (lane & 1) * 8`, `sfb` maps to `group` with `{0, 0}` selectors, and `ue8m0` exponent `0` represents `2^-127` (`0x00400000`), not `0.0`.
- **Permanent Rule**: Compile workstation Blackwell block-scaled cubins with `-arch=sm_120a`, tag module declarations and `profiles/*.toml` with `target_sm = "sm_120a"`, enforce zero register spill in `ptxas`, and validate against both portable dequantization (`W4A16`/`W8A16`) and official framework eager outputs on `sm_120` hardware.
- **Regression Gate**: Offline `nvcc --cubin -arch=sm_120a` + `makos verify --check-artifacts` ELF/ABI/SASS check plus native vs eager GPU logits alignment (`cos >= 0.999`, `KL < 1e-6`, exact top-1 and multi-step greedy decode parity).

## 7. Long-Context Global Attention Block-Barrier Scaling & Deep Sparse-MoE Alignment Metrics

- **Symptom**: Computing full-context global attention with a per-key `__syncthreads()` block reduction stalls at 256K context (`2 × seq_len` barriers per query); separately, comparing deep looped sparse-MoE hidden states across long repetitive prompts shows lower mid-sequence all-token cosine even when final-token logits (`cos > 0.9997`, `KL < 1e-10`) and 16-step greedy decode tokens match identically.
- **Root Cause**: Per-key block reductions serialize memory loads and stall warps on barriers at long context; in deep sparse-MoE architectures with many experts, 1-ULP BF16 or W4A4 rounding differences on repetitive mid-sequence tokens can flip top-K router selections without altering the final-token output distribution.
- **Permanent Rule**: Split KV iteration across warps with 64-bit (`4×BF16`) vectorized loads, warp-shuffle dot reductions, zero block barriers inside the KV loop, and a single end-of-loop warp online-softmax merge. Verify deep sparse-MoE models with per-visit hidden cosine on short prompts plus final-token logits cosine/KL and multi-step greedy decode parity on long-context (`> SWA window` and `> log-scaling floor`) prompts.
- **Regression Gate**: 64K and 256K (`262,144`-token) `VeriCache` DRAM + Local NVMe (`io_uring`) cascade spill parity tests (`dram_hit_pages > 0 && nvme_hit_pages > 0`, `logits_cosine >= 0.999`, exact greedy token match) alongside `bringup/align_hf.py` multi-length alignment checks.

## 8. Workspace Lifetime Reuse vs Offline `SpanDiff` Write-Set Inspection

- **Symptom**: Enabling static workspace lifetime aliasing (packing non-overlapping `Workspace` buffers into one shared device arena) during `makos diff` (`GpuSpanDiffRunner`) allows a later call within a bisected call range to overwrite a dead earlier workspace buffer before the range-end 64-byte write-set snapshot reads it, producing spurious `SpanDiff` mismatches.
- **Root Cause**: `plan_workspace_reuse` proves liveness safety for complete `Step` execution, where dead intermediates are never inspected again; `SpanDiff`, however, snapshots every buffer written anywhere inside `[lo, hi)` at the end of `run_call_range_eager`, implicitly extending every written workspace's observation point to `hi`.
- **Permanent Rule**: Keep workspace lifetime reuse enabled by default (`EngineConfig::disable_workspace_reuse = false`) for online serving and benchmarking, and explicitly set `EngineConfig::disable_workspace_reuse = true` inside `GpuSpanDiffRunner` and isolated sandbox probes so every buffer retains an unaliased backing slice during range-end inspection.
- **Regression Gate**: Pure-CPU multi-lane interference liveness tests in `makos/step/src/workspace_plan.rs` plus live GPU workspace reuse memory-savings & bit-identical logits parity test alongside `GpuSpanDiffRunner` localization tests in `templates/model-package/tests/gpu_toy.rs`.

## 9. CUPTI Hardware Event System Fallback (`sm_90a` vs `sm_120`), External Correlation API Domains, & `CUpti_ResourceData` Indirection

- **Symptom**: On Hopper (`sm_90a`) under CUDA 13.0.2 CUPTI: (1) `cuptiActivityEnableHWTrace(1)` returns `CUPTI_ERROR_NOT_SUPPORTED`; (2) `cuptiActivityPushExternalCorrelationId` succeeds silently while emitting zero `CUPTI_ACTIVITY_KIND_EXTERNAL_CORRELATION` records for eager `cuLaunchKernel` calls; (3) casting `cbdata` directly to `*const CUpti_GraphData` inside `CUPTI_CB_DOMAIN_RESOURCE` (`GRAPHNODE_CREATED` / `GRAPHNODE_CLONED`) triggers `SIGSEGV`; and (4) starting CUPTI after a CUDA Graph was captured while CUPTI was off yields unattributed `graphNodeId`s.
- **Root Cause**: (1) HES hardware timestamps require Blackwell (`sm_120+`), whereas Hopper (`sm_90a`) uses CUPTI Activity timestamps; (2) CUPTI only emits `ExternalCorrelation` records linking `(externalId, correlationId)` for API domains whose activity kinds are enabled (`CUPTI_ACTIVITY_KIND_DRIVER = 4` for bare `cuLaunchKernel` and `CUPTI_ACTIVITY_KIND_RUNTIME = 5` for cuBLASLt); (3) despite misleading doxygen wording in `cupti_callbacks.h`, `CUPTI_CB_DOMAIN_RESOURCE` always passes `*const CUpti_ResourceData` (`sizeof = 24`) whose `resourceDescriptor` field (offset 16) holds `*const CUpti_GraphData`; and (4) graph-node resource callbacks only fire when enabled during capture/instantiation.
- **Permanent Rule**: Enable `CUPTI_ACTIVITY_KIND_DRIVER` and `CUPTI_ACTIVITY_KIND_RUNTIME` alongside `EXTERNAL_CORRELATION` and `CONCURRENT_KERNEL` inside `begin_session` (and disable all four in `end_session`); always dereference `(*(cbdata as *const CUpti_ResourceData)).resourceDescriptor` (null-checked) to obtain `*const CUpti_GraphData`; negotiate `cuptiActivityEnableHWTrace(1)` opportunistically via `dlsym` with automatic fallback to `CuptiTimestampSource::ActivitySoftware`; and tag cached `CapturedGraph` entries with `cupti_attributed: bool` to perform a single automatic recapture when CUPTI tracing activates on a pre-existing unattributed graph.
- **Regression Gate**: CPU ABI offset verification test (`cupti_c_abi_layouts_match_cuda_13_headers` in `makos/cuda/src/cupti.rs` verifying `CUpti_ActivityKernel10`, `CUpti_ActivityExternalCorrelation`, `CUpti_ResourceData`, and `CUpti_GraphData`) plus live H20 (`sm_90a`) CUPTI eager + CUDA Graph multi-lane attribution tests (`gpu_cupti_eager_graph_multilane_l2_flush_and_workspace_reuse` in `makos/cuda/tests/gpu_runtime.rs` and `toy_workspace_reuse_bucketing_policy_hot_reload_workload_bench_and_sandbox` in `templates/model-package/tests/gpu_toy.rs`).

## 10. Single-Token CUDA Graph Shape Bucketing Isolation (`NULL_SLOT_ID` + Dedicated Pad Lease)

- **Symptom**: Padding a pure single-token autoregressive batch of `N` active sequences up to the next captured CUDA Graph bucket `B > N` corrupts live KV cache or recurrent `PerSeq` state if dummy padding entries reuse an active sequence's `page_table` or non-zero `slot_id`.
- **Root Cause**: Kernels unconditionally scatter KV writes into `page_table[seq * max_pages + ...]` and update `rec_state[slot_ids[seq]]`; pointing padded rows at live pages or live slots silently mutates in-flight request state.
- **Permanent Rule**: Allocate one dedicated isolated padding `Lease` owned by `GpuScheduler` for paged states and assign `NULL_SLOT_ID = 0` for all `PerSeq` padding rows (which kernels treat as a strict no-op), then truncate returned logits rows back to `actual_seqs` before sampling.
- **Regression Gate**: Live GPU shape-bucketing test in `templates/model-package/tests/gpu_toy.rs` verifying bounded `captured_graph_count` and exact logits parity for padded (`bs=3 -> bucket=4`) vs unpadded execution.

## 11. Blackwell (`sm_120`) Programmatic Dependent Launch (`pdl = true`) Silent Race After `cuBLASLt`

- **Symptom**: Enabling `pdl = true` (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`) on custom downstream consumer kernels after a `cuBLASLt` GEMM passed all short-prompt checks (`tokens <= 16`, where a custom GEMV ran instead of `cuBLASLt`), but caused a `1.2e6x` KL explosion (`1.38e-8` → `1.65e-2`) starting abruptly at `tokens >= 17` and disappeared completely when synchronizing between calls during tensor dumps.
- **Root Cause**: Blackwell `cuBLASLt` kernels natively emit `griddepcontrol.launch_dependents` before their final global-memory epilogue stores complete. Any subsequent kernel launched on the same stream with `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` starts executing immediately upon `launch_dependents`; if that consumer kernel does NOT explicitly execute `asm volatile("griddepcontrol.wait;");` before reading the prior kernel's output buffer, it silently reads stale or unwritten memory.
- **Permanent Rule**: Never set `pdl = true` on a `LaunchDecl` unless the target kernel explicitly inserts `griddepcontrol.wait` strictly prior to every memory read that depends on the preceding kernel (or has zero data dependency on the preceding kernel's outputs).
- **Regression Gate**: Frozen `e2e-logits` evaluation spanning both short (`tokens <= 16`) and multi-turn/longer (`tokens > 16`) prompts (`makos test --tier smoke`) paired with `makos diff` call-level isolation.

## 12. CUDA 13.0.2 `ptxas` (`sm_120a`) 64-Bit Pointer Truncation Inside Unrolled Multi-Row Loops

- **Symptom**: A multi-token (`M in 1..=4`) BF16 GEMV kernel using `y[m * N + n]` inside `#pragma unroll` crashed with `CUDA_ERROR_ILLEGAL_ADDRESS` on Blackwell (`sm_120a`) even though all index bounds were provably valid and `cuda-memcheck`/manual arithmetic confirmed in-bounds offsets.
- **Root Cause**: Disassembling the `sm_120a` cubin with `cuobjdump --dump-sass` revealed that `ptxas` (CUDA 13.0.2) emitted `UMOV UR5, URZ; ULEA; IADD.64` across the unrolled store offset computation, zeroing the high 32 bits of the 64-bit output base pointer `y` for `m > 0`.
- **Permanent Rule**: Avoid unrolled `base[m * stride + col]` 2D store indexing in hot Blackwell kernels when `m` is small; instead hoist `T* ptr = base + col;` before the loop and advance `ptr += stride;` with `#pragma unroll 1`, verifying emitted `sm_120a` SASS (`cuobjdump --dump-sass`) whenever an unrolled kernel raises unexplained illegal-address faults.
- **Regression Gate**: Multi-token (`M = 1, 2, 4`) GPU execution tests and `makos test --tier smoke` covering `M > 1` prompt steps.

## 13. Blackwell ITS Sub-Warp Shuffle Mask Deadlock & Shared-Memory Reduction WAR Hazard

- **Symptom**: (1) A sub-warp reduction calling `__shfl_xor_sync(0xffffffffu, v, offset)` inside a branch where only half-warps or quarter-warps were active deadlocked on Blackwell (`sm_120a`); (2) calling a shared-memory `block_reduce_sum` twice consecutively in the same kernel produced intermittent wrong results.
- **Root Cause**: (1) Independent Thread Scheduling (ITS) strictly requires the shuffle participation mask to match the exact active sub-warp lanes (`0xffff0000u`/`0x0000ffffu` for 16-lane, `0xffu << ((tid & 31) & ~7)` for 8-lane, `0xfu << ((tid & 31) & ~3)` for 4-lane); (2) returning `smem[0]` without a trailing `__syncthreads()` lets fast warps enter the next reduction and overwrite `smem[0]` before slower warps finish reading the previous reduction's result (WAR hazard).
- **Permanent Rule**: Always pass exact active-lane masks to `__shfl_*_sync` in sub-warp primitives, and always snapshot `float res = smem[0]; __syncthreads(); return res;` before leaving any reusable shared-memory block reduction.
- **Regression Gate**: Multi-prompt GPU numerical parity tests (`makos test --tier smoke`) exercising divergent block sizes and consecutive reductions.

## 14. Sliding-Window Attention Ring-Buffer Overwrite Race When `query_len > SWA_WINDOW`

- **Symptom**: Single-step prompt chunks longer than the sliding-window capacity (`query_len > SWA_WINDOW`, e.g. `2048 > 1024`) produced corrupted attention outputs for early tokens in the chunk when KV writes ran before attention.
- **Root Cause**: Writing all `query_len` keys/values into a fixed `SWA_WINDOW`-slot ring buffer (`pos % SWA_WINDOW`) prior to attention overwrote earlier tokens' K/V entries from the same chunk before earlier queries had attended to them.
- **Permanent Rule**: Execute sliding-window attention BEFORE committing the chunk to the ring buffer: for any key position `k_pos >= chunk_start_pos`, read K/V directly from the contiguous chunk input buffers (`k_in`/`v_in`), and read only prior-step keys (`k_pos < chunk_start_pos`) from the ring buffer; afterward commit only the final `min(query_len, SWA_WINDOW)` tokens of each sequence into the ring.
- **Regression Gate**: Multi-chunk and `query_len > SWA_WINDOW` prompt alignment tests against framework eager reference.

## 15. Sparse-MoE `when`-Tiling Crossover & `PerSeq` Mid-Generation Checkpoint Thrashing

- **Symptom**: (1) Switching a 128-choose-8 sparse MoE op from vectorized decode GEMV to a `M=16` Tensor-Core grouped GEMM at `tokens >= 5` looked fast on synthetic identical-token benchmarks (where all sequences routed to the same 8 experts), but caused a ~1.8x throughput regression in live `c=8`/`c=16` serving; (2) checkpointing large `PerSeq` recurrent slots (`163.66 MiB/slot`) on every 16-token generated page caused `+15–35%` TPOT degradation and slot thrashing under concurrent serving.
- **Root Cause**: (1) Under realistic diverse prompts across `E = 128, top_k = 8`, batch sizes `B = 8..16` activate `52..82` distinct experts with only `1.24..1.55` tokens per active expert — still deeply memory-bandwidth bound rather than `M=16` Tensor-Core bound; (2) mid-generation `PerSeq` snapshots copy hundreds of MiB per step for intermediate token offsets that multi-turn clients never resume from, exhausting tight GPU `PerSeq` pools.
- **Permanent Rule**: Keep sparse-MoE `when` thresholds on the vectorized decode path through `B <= 16` (switching to grouped Tensor-Core GEMM only once `tokens >= 17` gives meaningful token reuse per expert), and restrict `PerSeq` snapshots in tight-VRAM schedulers to explicit `History::Boundary` turn ends and page-aligned completion boundaries (or large stride intervals) rather than every generated page.
- **Regression Gate**: Live diverse-prompt `c=1/4/8/16` serving benchmarks, calibrated `policy_sim` trace replay (`run_trace_replay`), and 32 GB tight-VRAM multi-session eviction/rehydration stress benchmarks.

## 16. Multi-Bucket CUPTI `bubble_pct` Pollution Across Sequential Benchmark Buckets

- **Symptom**: Running `makos bench --out-profile-analysis` across a multi-bucket workload (e.g., 7 sequential buckets) reported artificially inflated `bubble_pct` (`> 80%`) and deflated `overlap_factor` even when each individual bucket had `< 3%` inter-kernel bubbles.
- **Root Cause**: Passing all bucket kernel records flattened into a single timeline caused `analyze_profile` to count the host-side inter-bucket setup, synchronization, and L2-flush gaps between separate buckets as GPU idle bubbles.
- **Permanent Rule**: Compute CUPTI span, active union, bubbles, and overlap per isolated step segment (`analyze_profile_segments` in `makos/verify/src/profile_analysis.rs`) and sum per-segment metrics across buckets rather than merging unrelated step timelines.
- **Regression Gate**: Unit test `analyze_profile_segments_excludes_inter_segment_pauses` in `makos/verify/src/profile_analysis.rs`.

## 17. Unscaled FP8 `__half2` Accumulation Overflow, Divergent `__shfl_sync` Ternaries, and Power-of-2 Smem Bank Conflicts

- **Symptom**: (1) Accumulating 32-element unscaled MXFP8 (`e4m3`, max `448.0`) × activation dot products inside `__half2` risks silent `Inf`/`NaN` overflow whenever `sum |x_i * w_i| > 65,504` before applying the `ue8m0` block scale; (2) placing `__shfl_sync(0xffffffffu, ...)` inside a lane-divergent ternary (`use_y ? __shfl_sync(..., y, l) : __shfl_sync(..., x, l)`) corrupted prefill logits (`mean_kl = 0.207`, `max_regret = 24.8 nats`); (3) power-of-2 shared-memory tile row strides (`[64][64]`, `[16][128]`) caused 8-way shared-memory bank conflicts on every `mma.m16n8k16` operand load, cutting grouped-MoE prefill throughput by `1.68x`.
- **Root Cause**: (1) Unlike E2M1 (`[-6, +6]`), unscaled E4M3 spans `[-448, +448]`, exceeding FP16's `65,504` dynamic range across 32 elements even for bounded activations; (2) `__shfl_sync(0xffffffffu, ...)` requires all 32 warp lanes to execute the exact same shuffle instruction unconditionally before any lane-divergent selection; (3) `64 * 2 B = 128 B = 32` banks maps all 8 `gid` rows in an `m16n8k16` warp tile onto the identical 4 shared-memory banks.
- **Permanent Rule**: Always accumulate unscaled FP8 block dot products in FP32 (either scalar FP32 or FP32-accumulating Tensor-Core MMA with deferred FP32 `ue8m0` scaling); hoist all `__shfl_sync(0xffffffffu, ...)` calls unconditionally outside lane-divergent branches/ternaries; and pad 16-bit Tensor-Core shared-memory tiles by `+8` elements (stride `= 4 mod 32` banks, keeping 16-byte `uint4` alignment) with ping-pong double buffering to achieve zero bank conflicts.
- **Regression Gate**: Frozen `e2e-logits` Parquet `smoke` gate (`step_bucket 0` KL `6.9e-9`, overall `mean_kl = 9.48e-4`, `0` non-finite steps) + Blackwell CUPTI HES prefill benchmark (`1.68x` grouped-MoE speedup).

## 18. Hybrid `pad_lease` `PerSeq` Slot Leak, Per-Program `SampledTokens` Soundness, and `SIGTERM` Parquet Drain

- **Symptom**: (1) `GpuScheduler` previously allocated its padding `Lease` via `pool.lease(cache, 1)`, pinning 1 `PerSeq` slot permanently even though padded rows always pass `NULL_SLOT_ID = 0` — leaking a full `PerSeq` frame and causing `per_seq_slots == 2` (`usable_slots == 1`) to reject 100% of requests with `ContextLength`; (2) checking `OutputRole::SampledTokens` globally rather than per dispatched `Step` program (and reading raw index `[0..seqs]` without checking `[tokens]` vs `[seqs]` layout) was unsound for heterogeneous or `swap_graph`-mutated graphs; (3) `makos serve` only awaited `SIGINT` (`Ctrl-C`), leaving 0-byte corrupt `--trace-dir` Parquet files when stopped by `SIGTERM`.
- **Root Cause**: (1) `Pool` lacked a paged-only lease path for padding; (2) `HotPathCache` did not track per-program `SampledTokens` writers or recompute them across `graph_gen` swaps; (3) the Axum graceful-shutdown future omitted Unix `SignalKind::terminate()`.
- **Permanent Rule**: Allocate `GpuScheduler::pad_lease` via `Pool::lease_paged_only` (0 `PerSeq` slots reserved); bind `OutputRole::SampledTokens` per `Step` program inside `HotPathCache::build` (re-projected automatically on `swap_graph`) and unpack both `[seqs]` and `[tokens]` layouts identically to `read_logits_slices_sized`, falling back cleanly to `OutputRole::Logits` + greedy argmax when a program omits `SampledTokens`; and await both `SIGINT` and Unix `SIGTERM` in `makos-serve`'s graceful-shutdown hook so `StepTraceWriter` Parquet footers flush deterministically.
- **Regression Gate**: CPU unit tests `lease_paged_only_preserves_all_per_seq_slots_even_when_single_usable_slot` (`makos-pool`), `discover_sampled_tokens_binding_tracks_exact_writing_programs` & `extract_sampled_tokens_supports_per_seq_and_per_token_and_rejects_mismatched_counts` (`makos-runtime`), plus live GPU `PER_SEQ_SLOTS=2` HTTP 200 and `SIGTERM` Parquet verification.




