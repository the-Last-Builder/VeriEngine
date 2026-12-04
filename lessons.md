# Engineering Lessons Learned

Permanent record of real GPU driver bugs, numerical discrepancies, multi-tier cache pathologies, and state-machine counterexamples resolved in this repository, following **Symptom → Root Cause → Permanent Rule + Regression Gate**.

---

## 1. Multi-Tier `VeriCache` Hydration Sequential-Scan LRU Thrashing

- **Symptom**: During multi-turn prefix rehydration with `LocalDram` + `LocalNvme` cascade spill (`dram_frames < total_published_pages`), Turn 2 hydrated 100% of shared prefix pages from `LocalNvme` (`dram_hits = 0`, `nvme_hits = 19`) even when 8+ shared prefix pages were resident in `LocalDram` before Turn 2 began.
- **Root Cause**: `ResidentResources::hydrate_device_spans_from_vericache` submitted keys in ascending logical page order (`0..N`). Because Turn 1 published pages `0..N` in order under LRU cascade tiering, the oldest pages (`0..M`) had spilled to `LocalNvme` while newer pages (`M..N`) stayed hot in `LocalDram`. Fetching `0..M` first promoted each NVMe page into `LocalDram` and evicted the still-unread hot `LocalDram` pages (`M..N`) to `LocalNvme` right before the loop reached them.
- **Permanent Rule**: Before calling `fetch_gpu_pipelined`, probe local tier locations with `makos_pool::probe_local` and schedule hot local tiers first (`LocalGpu` → `LocalDram` → `LocalNvme`/remote), then scatter returned `ReadHit` entries back into caller index order.
- **Regression Gate**: Live GPU multi-turn `VeriCache` DRAM + Local NVMe cascade spill parity test asserting both `dram_hit_pages > 0` and `nvme_hit_pages > 0` alongside exact output-token equality and tight logits parity against cold GPU recomputation (`makos/cuda/src/resident.rs`).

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
