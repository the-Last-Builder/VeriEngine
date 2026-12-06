# Engineering Lessons Learned

Permanent record of real GPU driver bugs, numerical discrepancies, multi-tier cache pathologies, and state-machine counterexamples resolved in this repository, following **Symptom → Root Cause → Permanent Rule + Regression Gate**.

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

