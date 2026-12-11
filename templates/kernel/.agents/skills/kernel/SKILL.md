---
name: kernel
description: Single-operator and fused CUDA kernel authoring, upstream `.cubin` mining, ABI verification, and subprocess sandbox screening for makos model packages.
---

# Kernel Engineering Skill (`templates/kernel/`)

**Read the compiler-verified wire schema reference first**:
- `makos/sdk/SCHEMAS.md` — Section 1 (`OpCandidate` / `OpPatch`), Section 4 (`KernelIndexManifest`), and Section 5 (embedded `StepGraph` IR wire types: `ModuleDecl`, `LocalTempDecl`, `LaunchSpec`, `LaunchAction`, `KernelArg`, `DimExpr`).

## 1. Scope & Allowed Paths

Operate strictly within a single kernel workspace (cloned from `templates/kernel/` or inside an external `(model x hardware)` repository's `kernels/` and `kernel_index/` directories). Never modify shared runtime internals (`makos/*` or `vericache/*`) from a kernel optimization task. If an operator requires a missing IR primitive or runtime capability, stop and report the contract gap.

## 2. ABI & Launch Contract

1. Every kernel entry point MUST be declared `extern "C" __global__`.
2. Kernel parameters MUST match the exact order and byte sizes declared in `OpDecl.params` and `LaunchAction::Kernel.args`:
   - Device pointers (`KernelArg::Param` / `KernelArg::Local`) pass as 8-byte pointers (with optional `byte_offset`).
   - Scalar expressions pass as `U32`, `I32`, `U64`, or `F32` via `KernelArg::Dim { expr, dtype }` or `KernelArg::Const(ScalarConst)`.
   - Struct arguments (`KernelArg::Pack(PackStruct)`) MUST use explicit C layout matching `PackStruct` alignment and padding.
   - TMA descriptors (`KernelArg::TensorMap(TensorMapDecl)`) are created and cached once per shape by the runtime.
3. **Architecture specificity**: Tag every `.cubin` module with its exact `target_sm` (`sm_90a` for Hopper H20/H100, `sm_120` for RTX PRO 6000 Blackwell). Never deploy `sm_100a`-only instructions (`tcgen05` / 2-CTA clusters) onto `sm_120` or `sm_90a`.
4. **No dynamic GPU allocations**: Never call `malloc` / `cuMemAlloc` / device-side heap allocation inside kernels. Request temporary memory via `OpPatch.locals` (`LocalTempDecl`) so the runtime allocates it inside the static workspace arena.

## 3. Authoring & Mining Workflow

1. **Inspect contract & hotspot**: Read `op_contract.json` and CUPTI `ProfileSummary` from `makos bench` to verify target shapes, dominant bottleneck (bandwidth vs compute vs launch bubble), and required numerical tolerances.
2. **Build or Mine**:
   - Authored CUDA source: `python3 build.py --arch sm_120 --src src/residual_add.cu --out-dir blobs` compiles a `.cubin`, stores it content-addressed at `blobs/<sha256>`, and emits `candidate.json` (`OpCandidate`).
   - Upstream binary mining: `python3 mine.py --from-cubin <path.cubin> --family <name> --variant <variant> --entry <sym> --arch <sm> --out-dir blobs` (add `--candidate-out candidate.json --target-op <op>` to also emit a `Mined` provenance `OpCandidate` JSON) hashes `.cubin` bytes, records ABI evidence, and generates a `kernel_index/<family>.toml` entry.
3. **Static & Local Gate** (budget: <= 2 min): Run `python3 checks/local_unit.py` and `makos verify --candidate candidate.json --kernel-index kernel_index/<family>.toml --blobs-dir blobs`.
4. **Subprocess Sandbox Screen** (budget: <= 30 s): Run `makos sandbox --candidate candidate.json --timeout-secs 30`. The disposable worker validates ELF/ABI/SASS and tests boundary shapes (`1`, mid, `max`) for crashes, illegal memory accesses, hangs, and `NaN`/`Inf` without loading model weights.
5. **In-Situ Benchmark & Numerical Gate** (budget: <= 5 min):
   - `makos bench --workload workload.toml --candidate candidate.json` (8x L2 flush + CUPTI hardware/activity timing + `when` interval solve + greedy `confirm` + tail `guard`).
   - `makos logits check --profile profiles/optimized.toml --candidate candidate.json` (frozen `.logits` KL / flip-regret gate).
   - On numerical failure, localize immediately via `makos diff --profile-a profiles/reference.toml --candidate candidate.json`.

## 4. Five Non-Negotiable Engineering Rules

1. **Always bound-check every thread** (`idx < count`, `t < tokens`, `d < hidden`) and verify non-aligned tail shapes (`1`, `3`, `17`, `max`) — vectorized `float4` / `uint4` paths must fall back cleanly when alignment or count is not a multiple of the vector width.
2. **Respect `NULL_SLOT_ID == 0` for `PerSeq` recurrent states**: padding rows during CUDA Graph shape bucketing pass `slot == 0`; kernels MUST treat `slot == 0` as a strict no-op without writing state memory.
3. **Never ship unmeasured `[[pick]]` entries**: every `[[pick]]` in `kernel_index/<family>.toml` MUST carry a 64-hex `bench_report_sha256` from a real `makos bench` run.
4. **Keep `candidate.json` self-contained and reproducible**: always record exact `provenance.repro_cmd` and content-addressed `sha256`.
5. **Check `lessons.md` before debugging**: consult the **Kernel** section of the repository root `lessons.md` (including Lessons 6, 7, 9, 11–14, 17, and 19–22 covering Blackwell `sm_120a` block-scaled MMA, extended smem/16-CTA cluster driver opt-ins, 1-CTA vs cluster PDL trigger placement, `pdl = true` after `cuBLASLt`, `ptxas` 64-bit pointer truncation inside unrolled multi-row loops, ITS sub-warp shuffle masks, SWA ring-buffer overwrite races, unscaled FP8 `__half2` overflow, divergent `__shfl_sync` ternaries, power-of-2 shared-memory bank conflicts, multi-sequence FA2 `r_in_seg` guards + native BF16 PV MMA, and CUDA 13.0 `L2::cache_hint` safety).
