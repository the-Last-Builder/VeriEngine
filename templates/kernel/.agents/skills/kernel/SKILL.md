---
name: kernel
description: Kernel authoring, VeriKernel input inspection, ABI checks and sandbox screening for VeriEngine model packages.
---

# Kernel Engineering Skill (`templates/kernel/`)

For VeriKernel work, start with the [approved authoring contract](../../../../../docs/verikernel.md#typed-ptx-and-hints). The [checkout guide](../../../../../verikernel/docs/development.md) describes the available tools. The standalone CUDA template is a separate development path, not a source of formally approved kernels.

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
3. **Architecture specificity**: Tag every `.cubin` module with its exact `target_sm` (`sm_90a` for Hopper WGMMA, `sm_120a` for Blackwell MMA). Never deploy `sm_100a`-only instructions (`tcgen05` / 2-CTA clusters) onto `sm_120` or `sm_90a`.
4. **No dynamic GPU allocations**: Never call `malloc` / `cuMemAlloc` / device-side heap allocation inside kernels. Request temporary memory via `OpPatch.locals` (`LocalTempDecl`) so the runtime allocates it inside the static workspace arena.

## 3. Authoring & Verification Workflow

1. **Inspect contract & hotspot**: Read `op_contract.json` and CUPTI `ProfileSummary` from `veriengine bench` to verify target shapes, dominant bottleneck (bandwidth vs compute vs launch bubble), and required numerical tolerances.
2. **Compile to `.cubin`**: For a standalone CUDA C++ build, use `python3 build.py --arch sm_120 --src src/residual_add.cu --out-dir blobs`. Package the exact cubin at `blobs/<sha256>` with its matching `candidate.json` (`OpCandidate`). The current VeriKernel inspection command does not build or approve this artifact.
3. **Static & Local Gate** (budget: <= 2 min): Run `python3 checks/local_unit.py` and `veriengine verify --candidate candidate.json`.
4. **Subprocess Sandbox Screen** (budget: <= 30 s): Run `veriengine sandbox --candidate candidate.json --timeout-secs 30`. The disposable worker validates ELF/ABI/SASS and tests boundary shapes (`1`, mid, `max`) for crashes, illegal memory accesses, hangs, and `NaN`/`Inf` without loading model weights.
5. **In-Situ Benchmark & Numerical Gate** (budget: <= 5 min):
   - `veriengine bench --workload workload.toml --candidate candidate.json` (8x L2 flush + CUPTI hardware/activity timing + `when` interval solve + greedy `confirm` + tail `guard`).
   - `veriengine logits check --profile profiles/optimized.toml --candidate candidate.json` (frozen `.logits` KL / flip-regret gate).
   - On numerical failure, localize immediately via `veriengine diff --profile-a profiles/reference.toml --candidate candidate.json`.

### VeriKernel inputs and inspection

**Target workflow:** bind the independently approved math definition and actual launch, then implement the kernel with Typed PTX and ordinary Rust helpers. Authors may attach readable, untrusted hints to explain mathematical correspondence, producer identity and relations worth tracking. No handwritten proofs, duplicate spec, external PTX certification or checker edits. Removing hints must leave the same program, launch, obligations and emitted PTX.

**Checked scalar path:** for the supported straight-line F32 subset, use [typed Rust authoring and verification](../../../../../verikernel/docs/development.md#scalar-verification). Call `verikernel_check::verify` with the independently approved specification, actual program and actual launch. `k.hint(result).represents(op.math().y, [i])` can accelerate reference evaluation. Compare against `None`. Only `Pass` binds checked PTX to those inputs; a changed budget needs a new verification. It does not certify the template cubin or `OpCandidate`.

**Experimental tools:** read the [generated authoring API](../../../../../tools/ptx-dsl/PUBLIC_API.rs) and [builder guide](../../../../../tools/ptx-dsl/README.md). `KernelBuilder::finish_with_hints()` automatically retains optional index, address, guard and loop candidates. The JSON is not the target typed hint API and is not an input to `inspect`. For the inspection fixture only, keep the Rust math source and manifest independent of the implementation, and bind the exact entry, ABI, target, block, grid and pointer order in the launch JSON.

Avoid `L_` symbols and use `if_then` for a guard without an else body: an explicit empty `if_else` emits an extra branch and label. `verikernel_format::encode_ptx` produces canonical bytes from `verikernel_model::KernelProgram` and `verikernel_model::launch::CoreLaunch`. `verikernel_check::bind_ptx` checks complete canonical bytes once. On a match, reuse `BoundPtx::find_access` for indexed F32 queries with optional typed candidates, not JSON. Even an exact canonical byte match and a recognized access do not prove bounds, coverage or kernel correctness.

For one element per thread in a 1D launch, pass the actual block width to `global_index_1d(block_x)` and the element size in bytes to `global_addr_1d`. The builder does not set or check the launch. Rule out duplicate indices and 32-bit wrap before widening, and guard the tail. The DSL's `vector_copy` example is outside the `inspect` subset.

The current public VeriKernel command only inspects inputs. From the shared repository root, with the kernel inputs mounted in the container:

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- inspect \
  --ptx kernel.ptx --math spec.rs --spec spec.json --launch launch.json
```

It prints `INSPECT ONLY · not verified` and exits 2 on input errors. It does not prove the kernel, assign a verdict, assemble a cubin, produce an in-toto attestation, or emit an `OpCandidate`; there is no authorization to deploy. The accepted example and current two-buffer, single-thread F32 PTX subset restrictions are in the [development guide](../../../../../verikernel/docs/development.md). `tools/ptx-sim` is a CPU diagnostic simulator and experiment tool with no runtime or verifier dependency, not a proof. Keep the sandbox, logits and in-situ gates independent; inspection does not replace them.

For [synchronous block replay](../../../../../verikernel/docs/development.md#synchronous-blocks), use whole warps, check shared row spans and publication before loading and before reusing storage, and compare all observed MMA slots against independent mathematics. A CTA certificate does not cover asynchronous groups, WGMMA or device deployment.

Do not loosen tolerances to make a candidate pass. Match BF16 and FP16 conversions to the declared dtype, not just the element width ([Lesson 55](../../../../../lessons.md#55-equal-width-bf16-and-fp16-reinterpretation-across-kernel-boundaries)). Preserve range endpoints and budgets on JSON round trips ([Lesson 60](../../../../../lessons.md#60-json-rounding-of-bounds)). See [development](../../../../../verikernel/docs/development.md) for the current CPU checks and simulator experiments.

## 4. Five Non-Negotiable Engineering Rules

1. **Always bound-check every thread** (`idx < count`, `t < tokens`, `d < hidden`) and verify non-aligned tail shapes (`1`, `3`, `17`, `max`) — vectorized `float4` / `uint4` paths must fall back cleanly when alignment or count is not a multiple of the vector width.
2. **Respect `NULL_SLOT_ID == 0` and 4096 B physical VMM frame strides for state pools**: padding rows during CUDA Graph shape bucketing pass `slot == 0` (treat as strict no-op without writing state memory), and kernels indexing `PAGED_ARENA` or `PER_SEQ_ARENA` base pointers directly MUST stride physical page/slot IDs by `paged_frame_bytes()` / `per_seq_frame_bytes()` (4096 B aligned; see Lesson 46).
3. **Always gate performance in situ**: never promote a candidate based on isolated microbenchmarks; confirm weighted GPU-second improvement and tail guard safety via `veriengine bench`.
4. **Keep `candidate.json` self-contained and reproducible**: always record exact `provenance.repro_cmd` and content-addressed `sha256`.
5. **Check `lessons.md` before debugging**: consult the **Kernel** section of the repository root `lessons.md` (including Lessons 6, 7, 9, 11–14, 17, and 19–22 covering Blackwell `sm_120a` block-scaled MMA, extended smem/16-CTA cluster driver opt-ins, 1-CTA vs cluster PDL trigger placement, `pdl = true` after `cuBLASLt`, `ptxas` 64-bit pointer truncation inside unrolled multi-row loops, ITS sub-warp shuffle masks, SWA ring-buffer overwrite races, unscaled FP8 `__half2` overflow, divergent `__shfl_sync` ternaries, power-of-2 shared-memory bank conflicts, multi-sequence FA2 `r_in_seg` guards + native BF16 PV MMA, and CUDA 13.0 `L2::cache_hint` safety).
