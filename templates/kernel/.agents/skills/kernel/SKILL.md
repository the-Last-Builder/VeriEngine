---
name: kernel
description: Kernel authoring, VeriKernel certification, ABI checks and sandbox screening for VeriEngine model packages.
---

# Kernel Engineering Skill (`templates/kernel/`)

**Read the compiler-verified wire schema reference first**:
- `veriengine/sdk/api/schemas.md` — Section 1 (`OpCandidate` / `OpPatch`) and Section 4 (embedded `StepGraph` IR wire types: `ModuleDecl`, `LocalTempDecl`, `LaunchSpec`, `LaunchAction`, `KernelArg`, `DimExpr`).

## 1. Scope & Allowed Paths

Operate strictly within a single kernel workspace (cloned from `templates/kernel/` or inside an external `(model x hardware)` repository's `kernels/` directory). Never modify shared runtime internals (`veriengine/*` or `vericache/*`) from a kernel optimization task. If an operator requires a missing IR primitive or runtime capability, stop and report the contract gap.

## 2. ABI & Launch Contract

1. Use `extern "C" __global__` for CUDA C++ kernels and `.visible .entry` for canonical PTX.
2. Match each PTX entry's parameter order and byte sizes in `LaunchAction::Kernel.args`. Resolve each argument against the original `OpDecl.params` or `OpDecl.locals`.
   - Device pointers (`KernelArg::Slice` with `OpResource::Param` or `OpResource::Local`) pass as 8-byte pointers (with optional `byte_offset`).
   - Scalar expressions pass as `U32`, `I32`, `U64`, or `F32` via `KernelArg::Dim { expr, dtype }` or `KernelArg::Const(ScalarConst)`.
   - Struct arguments (`KernelArg::Pack(PackStruct)`) MUST use explicit C layout matching `PackStruct` alignment and padding.
   - TMA descriptors (`KernelArg::TensorMap(TensorMapDecl)`) are created and cached once per shape by the runtime.
3. **Architecture specificity**: Tag every `.cubin` module with its exact `target_sm` (`sm_90a` for Hopper WGMMA, `sm_120a` for Blackwell MMA in the VeriKernel flagship corpus). Never deploy `sm_100a`-only instructions (`tcgen05` / 2-CTA clusters) onto `sm_120` or `sm_90a`.
4. **No dynamic GPU allocations**: Never call `malloc` / `cuMemAlloc` / device-side heap allocation inside kernels. Request temporary memory via `OpPatch.locals` (`LocalTempDecl`) so the runtime allocates it inside the static workspace arena.

## 3. Authoring & Verification Workflow

1. **Inspect contract & hotspot**: Read `op_contract.json` and CUPTI `ProfileSummary` from `veriengine bench` to verify target shapes, dominant bottleneck (bandwidth vs compute vs launch bubble), and required numerical tolerances.
2. **Compile to `.cubin`**: For proof-carrying PTX follow the VeriKernel workflow below. For a standalone CUDA C++ build, use `python3 build.py --arch sm_120 --src src/residual_add.cu --out-dir blobs`. A standalone build is not a VeriKernel certification. Package the exact cubin at `blobs/<sha256>` with its matching `candidate.json` (`OpCandidate`).
3. **Static & Local Gate** (budget: <= 2 min): Run `python3 checks/local_unit.py` and `veriengine verify --candidate candidate.json`.
4. **Subprocess Sandbox Screen** (budget: <= 30 s): Run `veriengine sandbox --candidate candidate.json --timeout-secs 30`. The disposable worker validates ELF/ABI/SASS and tests boundary shapes (`1`, mid, `max`) for crashes, illegal memory accesses, hangs, and `NaN`/`Inf` without loading model weights.
5. **In-Situ Benchmark & Numerical Gate** (budget: <= 5 min):
   - `veriengine bench --workload workload.toml --candidate candidate.json` (8x L2 flush + CUPTI hardware/activity timing + `when` interval solve + greedy `confirm` + tail `guard`).
   - `veriengine logits check --profile profiles/optimized.toml --candidate candidate.json` (frozen `.logits` KL / flip-regret gate).
   - On numerical failure, localize immediately via `veriengine diff --profile-a profiles/reference.toml --candidate candidate.json`.

### Proof-carrying PTX with VeriKernel

Read the [architecture](../../../../../verikernel/docs/architecture.md) and [authoring API](../../../../../verikernel/dsl/PUBLIC_API.rs). Keep `spec.json` independent of the implementation and bind the exact entry, ABI, target, grid, block, shared memory and tensor maps in `launch.json`.

Use one source per invocation: `--ir` for VKIR or `--ptx` for liftable PTX. Both `verify` and `compile` accept either form. From the shared repository root, with the kernel inputs mounted in the container:

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- verify \
  --ptx kernel.ptx --spec spec.json --launch launch.json
./script/verify exec cargo run --offline --locked -p verikernel-cli -- compile \
  --ir kernel.vkir.json --spec spec.json --launch launch.json \
  --out-cubin kernel.cubin --out-attestation statement.json
```

The dependency-free `dsl` produces candidates, `sim` evaluates examples, and `synth` proposes witnesses. Only `certified` checks the program against `spec_model`, `hardware_numerics` and `ptx_semantics`. The `cli` assembles only the checked PTX emission. Claim verification of an input PTX file only when it matches that emission byte for byte. `--out-attestation` is optional in-toto provenance; it never replaces checking. Keep the sandbox and in-situ gates even after successful certification.

Do not loosen tolerances to make a candidate pass. Match BF16 and FP16 conversions to the declared dtype, not just the element width ([Lesson 55](../../../../../lessons.md#55-equal-width-bf16-and-fp16-reinterpretation-across-kernel-boundaries)). Preserve range endpoints and budgets on JSON round trips ([Lesson 60](../../../../../lessons.md#60-json-rounding-of-bounds)). See [development](../../../../../verikernel/docs/development.md) for the full Z3 gate and flagship benchmarks.

## 4. Five Non-Negotiable Engineering Rules

1. **Always bound-check every thread** (`idx < count`, `t < tokens`, `d < hidden`) and verify non-aligned tail shapes (`1`, `3`, `17`, `max`) — vectorized `float4` / `uint4` paths must fall back cleanly when alignment or count is not a multiple of the vector width.
2. **Respect `NULL_SLOT_ID == 0` and 4096 B physical VMM frame strides for state pools**: padding rows during CUDA Graph shape bucketing pass `slot == 0` (treat as strict no-op without writing state memory), and kernels indexing `PAGED_ARENA` or `PER_SEQ_ARENA` base pointers directly MUST stride physical page/slot IDs by `paged_frame_bytes()` / `per_seq_frame_bytes()` (4096 B aligned; see Lesson 46).
3. **Always gate performance in situ**: never promote a candidate based on isolated microbenchmarks; confirm weighted GPU-second improvement and tail guard safety via `veriengine bench`.
4. **Keep `candidate.json` self-contained and reproducible**: always record exact `provenance.repro_cmd` and content-addressed `sha256`.
5. **Check `lessons.md` before debugging**: consult the **Kernel** section of the repository root `lessons.md` (including Lessons 6, 7, 9, 11–14, 17, and 19–22 covering Blackwell `sm_120a` block-scaled MMA, extended smem/16-CTA cluster driver opt-ins, 1-CTA vs cluster PDL trigger placement, `pdl = true` after `cuBLASLt`, `ptxas` 64-bit pointer truncation inside unrolled multi-row loops, ITS sub-warp shuffle masks, SWA ring-buffer overwrite races, unscaled FP8 `__half2` overflow, divergent `__shfl_sync` ternaries, power-of-2 shared-memory bank conflicts, multi-sequence FA2 `r_in_seg` guards + native BF16 PV MMA, and CUDA 13.0 `L2::cache_hint` safety).
