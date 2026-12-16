---
name: kernel
description: Single-operator and fused CUDA kernel authoring, ABI verification, and subprocess sandbox screening for makos model packages.
---

# Kernel Engineering Skill (`templates/kernel/`)

**Read the compiler-verified wire schema reference first**:
- `makos/sdk/api/schemas.md` — Section 1 (`OpCandidate` / `OpPatch`) and Section 4 (embedded `StepGraph` IR wire types: `ModuleDecl`, `LocalTempDecl`, `LaunchSpec`, `LaunchAction`, `KernelArg`, `DimExpr`).

## 1. Scope & Allowed Paths

Operate strictly within a single kernel workspace (cloned from `templates/kernel/` or inside an external `(model x hardware)` repository's `kernels/` directory). Never modify shared runtime internals (`makos/*` or `vericache/*`) from a kernel optimization task. If an operator requires a missing IR primitive or runtime capability, stop and report the contract gap.

## 2. ABI & Launch Contract

1. Use `extern "C" __global__` for CUDA C++ kernels and `.visible .entry` for canonical PTX.
2. Match each PTX entry's parameter order and byte sizes in `LaunchAction::Kernel.args`. Resolve each argument against the original `OpDecl.params` or `OpDecl.locals`.
   - Device pointers (`KernelArg::Slice` with `OpResource::Param` or `OpResource::Local`) pass as 8-byte pointers (with optional `byte_offset`).
   - Scalar expressions pass as `U32`, `I32`, `U64`, or `F32` via `KernelArg::Dim { expr, dtype }` or `KernelArg::Const(ScalarConst)`.
   - Struct arguments (`KernelArg::Pack(PackStruct)`) MUST use explicit C layout matching `PackStruct` alignment and padding.
   - TMA descriptors (`KernelArg::TensorMap(TensorMapDecl)`) are created and cached once per shape by the runtime.
3. **Architecture specificity**: Tag every `.cubin` module with its exact `target_sm` (`sm_90a` for Hopper H20/H100, `sm_120` for RTX PRO 6000 Blackwell). Never deploy `sm_100a`-only instructions (`tcgen05` / 2-CTA clusters) onto `sm_120` or `sm_90a`.
4. **No dynamic GPU allocations**: Never call `malloc` / `cuMemAlloc` / device-side heap allocation inside kernels. Request temporary memory via `OpPatch.locals` (`LocalTempDecl`) so the runtime allocates it inside the static workspace arena.

## 3. Authoring & Verification Workflow

1. **Inspect contract & hotspot**: Read `op_contract.json` and CUPTI `ProfileSummary` from `makos bench` to verify target shapes, dominant bottleneck (bandwidth vs compute vs launch bubble), and required numerical tolerances.
2. **Compile to `.cubin`**: Use any offline compiler frontend (CUDA C++, CUTLASS/CuTe-DSL, or Triton) to emit a content-addressed `.cubin` at `blobs/<sha256>` and a matching `candidate.json` (`OpCandidate`), e.g. `python3 build.py --arch sm_120 --src src/residual_add.cu --out-dir blobs`.
3. **Static & Local Gate** (budget: <= 2 min): Run `python3 checks/local_unit.py` and `makos verify --candidate candidate.json`.
4. **Subprocess Sandbox Screen** (budget: <= 30 s): Run `makos sandbox --candidate candidate.json --timeout-secs 30`. The disposable worker validates ELF/ABI/SASS and tests boundary shapes (`1`, mid, `max`) for crashes, illegal memory accesses, hangs, and `NaN`/`Inf` without loading model weights.
5. **In-Situ Benchmark & Numerical Gate** (budget: <= 5 min):
   - `makos bench --workload workload.toml --candidate candidate.json` (8x L2 flush + CUPTI hardware/activity timing + `when` interval solve + greedy `confirm` + tail `guard`).
   - `makos logits check --profile profiles/optimized.toml --candidate candidate.json` (frozen `.logits` KL / flip-regret gate).
   - On numerical failure, localize immediately via `makos diff --profile-a profiles/reference.toml --candidate candidate.json`.

### Two launches for one logical operator

The [partition examples](../../../partition/) supply two `sm_120a` PTX kernels for one
residual-add and RMSNorm formula. Run the [VeriGraph example](../../../../../verikernel/README.md#verigraph-partitioning)
from the repository root. The request names the cut and optionally selects the dtype of each
intermediate. The compiler derives both stage interfaces and binds the local temporary.
Use `arg_map` when PTX names or positions differ. Feed the original StepGraph through the
request's `graph` field to check call sites before benchmarking. Keep the separate numerical
and performance gates for each implementation.

For each BF16 or FP16 temporary, match both the producer conversion and the consumer
decoder to the declared dtype. See [Lesson 55](../../../../../lessons.md#55-equal-width-bf16-and-fp16-reinterpretation-across-kernel-boundaries)
for a counterexample where equal pointer and element widths hid a format mismatch.

Check the final bindings with `verify --spec model.json --graph final.json --json` using
the independent model contract. Preserve all observable outputs and state updates.
Report per-output precision separately from the mathematical verdict.
For a concrete discrepancy, add `--sample inputs.json` and preserve the sample,
the model contract, the actual graph and the kernel evidence together.
For repeated calls add `--inductive`. Preserve the state input ranges and per-output
budgets. Check the resulting state relation and the obligations in every dispatch region.
See the [replay examples](../../../../../verikernel/docs/model-verification.md)
for independent, fused and repartitioned implementations of the same branched formula.

Review the following regressions when changing model verification.
- [Lesson 56](../../../../../lessons.md#56-swapped-inputs-across-verified-calls) covers per-call logical identity.
- [Lesson 57](../../../../../lessons.md#57-hidden-history-updates) covers slot selection, preservation and loop-carried reads.
- [Lesson 58](../../../../../lessons.md#58-explicit-rounding-and-intermediate-error) covers casts and branched error propagation.
- [Lesson 59](../../../../../lessons.md#59-vacuous-dense-output-coverage) covers total inverse witnesses.
- [Lesson 60](../../../../../lessons.md#60-json-rounding-of-bounds) covers binary64 contract round trips.
- [Lesson 61](../../../../../lessons.md#61-positional-bindings-and-live-simulator-buffers) covers name permutations and live buffers during simulation.
- [Lesson 62](../../../../../lessons.md#62-attention-after-a-rounded-residual) covers cancellation in attention and sample budgets.

## 4. Five Non-Negotiable Engineering Rules

1. **Always bound-check every thread** (`idx < count`, `t < tokens`, `d < hidden`) and verify non-aligned tail shapes (`1`, `3`, `17`, `max`) — vectorized `float4` / `uint4` paths must fall back cleanly when alignment or count is not a multiple of the vector width.
2. **Respect `NULL_SLOT_ID == 0` and 4096 B physical VMM frame strides for state pools**: padding rows during CUDA Graph shape bucketing pass `slot == 0` (treat as strict no-op without writing state memory), and kernels indexing `PAGED_ARENA` or `PER_SEQ_ARENA` base pointers directly MUST stride physical page/slot IDs by `paged_frame_bytes()` / `per_seq_frame_bytes()` (4096 B aligned; see Lesson 46).
3. **Always gate performance in situ**: never promote a candidate based on isolated microbenchmarks; confirm weighted GPU-second improvement and tail guard safety via `makos bench`.
4. **Keep `candidate.json` self-contained and reproducible**: always record exact `provenance.repro_cmd` and content-addressed `sha256`.
5. **Check `lessons.md` before debugging**: consult the **Kernel** section of the repository root `lessons.md` (including Lessons 6, 7, 9, 11–14, 17, and 19–22 covering Blackwell `sm_120a` block-scaled MMA, extended smem/16-CTA cluster driver opt-ins, 1-CTA vs cluster PDL trigger placement, `pdl = true` after `cuBLASLt`, `ptxas` 64-bit pointer truncation inside unrolled multi-row loops, ITS sub-warp shuffle masks, SWA ring-buffer overwrite races, unscaled FP8 `__half2` overflow, divergent `__shfl_sync` ternaries, power-of-2 shared-memory bank conflicts, multi-sequence FA2 `r_in_seg` guards + native BF16 PV MMA, and CUDA 13.0 `L2::cache_hint` safety).
