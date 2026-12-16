---
name: verikernel
description: Author, formally verify, diagnose SMT witnesses for, and compile Hopper sm_90/sm_90a and Blackwell sm_120/sm_120a PTX kernels into verified makos OpCandidates using verikernel.
---

# verikernel — Coding Agent Workflow for Verified Hopper (`sm_90a`) & Blackwell (`sm_120a`) PTX Kernels

Use this workflow whenever authoring, optimizing, or verifying a Hopper (`sm_90` / `sm_90a`) or Blackwell (`sm_120` / `sm_120a`) PTX kernel for `makos`.

## Golden Rules

1. **PTX is the sole ground truth**: Never assume a kernel emitted by `verikernel-dsl` or an Agent is correct until `verikernel verify` exits `0` (`PASS`) under dual-SMT (`--solver dual`) across all 5 domains (`contract,memory,sync,functional,numerics`).
2. **Never edit `OpSpec` to make a buggy PTX pass**: `OpSpec` is the immutable mathematical specification. Fix the PTX (or `LaunchBinding` when tuning grid/block/SMEM/PDL/cluster parameters). When fusing multiple ops, derive the fused `OpSpec` and `FusionPlan` mechanically with `verikernel fuse-spec` instead of hand-writing a fused spec, then pass `--fusion-plan` to `verikernel compile` so the canonical `OpSpec` SHA-256 and `FusePatternSpec` ABI are locked end-to-end.
3. **Never skip `verikernel compile`**: `verikernel compile` unconditionally enforces full 5-domain dual-SMT verification, derives target SM solely from `launch.target_sm`, enforces zero `ptxas` register spills/stack frame across every entry and helper function, verifies static SMEM <= `launch.static_smem_bytes`, and stages `.cubin` + `OpCandidate` atomically so existing files are never modified on failure.
4. **Stay inside the canonical Hopper (`sm_90`/`sm_90a`) & Blackwell (`sm_120`/`sm_120a`) subset**: Use `verikernel-dsl` primitives (`KernelBuilder`, `ExternSmemArena`, `SmemSlice`, `TensorMapHandle`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords` in `verikernel/dsl/src/` and `verikernel/dsl/PUBLIC_API.rs`) or emit canonical PTX 8.7. Never emit `sm_100a`-only instructions (`tcgen05` / 2-CTA MMA), never emit raw PTX `%warpid`/`%nwarpid` (volatile physical SM warp slot — always compute logical CTA warp from `%tid`, e.g., `%tid.x >> 5`), always materialize `.param` `CUtensorMap` descriptors with `cvta.param.u64`, always pair Hopper `wgmma` SMEM descriptors with `Xor32B`/`Xor64B`/`Xor128B` swizzled TMA tiles (never flat `>= 32B` `NoSwizzle`), and for Hopper `sm_90a` NVSwitch collectives always use typed `.v4.bf16x2`/`.v4.f32` `multimem.st` (never untyped `.v4.b32`), place `fence.proxy.alias` in CTA-uniform context after `bar.sync 0`, and use modular wraparound-safe `spin_acquire_u32_at_least` (`sub.u32` + `setp.lt.s32 < 0`).

## Standard Agent Loop

### 1. Author or Optimize PTX
- Author with `verikernel-dsl` (`verikernel/docs/primitives-guide.md`) or edit `.ptx` directly.
- Bind `.visible .entry <name>(...)` parameters to `spec.json` `params` either by name or explicitly via `launch.json` `arg_map` (`verikernel::ptx::resolve_entry_params` enforces exact ABI bit-widths and guarantees `verikernel compile` emits matching `makos` `KernelArg`s).

### 2. Verify with `verikernel verify`
Run inside the pinned verification container (`./script/verify exec ...`):

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- verify \
  --ptx path/to/kernel.ptx \
  --spec path/to/spec.json \
  --launch path/to/launch.json \
  --solver dual \
  --require contract,memory,sync,functional,numerics \
  --json
```

Inspect exit code and output (all diagnostic `code` values are `PascalCase`, and text `failure · ...` lines always carry 6 fields including `witness=...`):
- Exit `0` (`PASS`): All required domains proved by both `Z3` and `CVC5` (`--help` / `--version` also exit `0`).
- Exit `1` (`FAIL`): CLI flag/input errors (`InvalidCliArg`, `IoRead*`, `Invalid*Json`), verification failures, or `compile` Gate 2/3 errors (`PtxasCompileError`, `MakosAdapterError`); read `failures[]` (`domain`, `code`, `line`, `witness`, `message`).
- Exit `2` (`INCONCLUSIVE`): Check `failures[]` for unsupported PTX instruction, solver timeout, or solver disagreement — simplify control flow or addressing into the canonical subset rather than disabling domains.

### 3. Diagnose Witnesses by Domain
- **`contract`**: Fix `.target` (`sm_90`/`sm_90a`/`sm_120`/`sm_120a`) and architecture gating (`wgmma`, `setmaxnreg`, `.multicast::cluster`, and `multimem.*` require `sm_90`/`sm_90a`; block-scaled `mxfp8`/`nvfp4` require `sm_120a`), `.entry` ABI / `arg_map` / `.param` bit-widths, writable buffer non-aliasing (`WritableBufferAlias`), `TensorMapBinding` (`interleave == "none"`, `box_dims`/`elem_strides`), `MultiGpuBinding` (`world_size >= 2`, `sync_channels.len() <= 1`, no mixing `PeerTable` and `Multicast` in one kernel), block/grid dims, or `launch.json` `static_smem_bytes` / `cluster_ctas` / `pdl`. Never read raw `%warpid`/`%nwarpid` (use `%tid.x >> 5`).
- **`memory`**: Use the concrete `(ctaid, tid, dim)` witness to locate the out-of-bounds offset (`GlobalInBounds` including load-site `AuxTableLoad` on peer-table/epoch pointers — never hoist `ld.global.u64 [peer_table + peer * 8]` outside `slot >= 0` guards), missing `slot != 0 && slot < n_slots` guard, 32-bit address truncation/wraparound (`U32OffsetNoOverflow` / `Int32AddressOverflow`; use `mul.wide` / `mad.wide`), global, cross-rank, multi-CTA sync-channel `cta_coord`, or shared access race (`GlobalAccessDisjoint` / `SharedAccessDisjoint`), uninitialized shared read (`SharedReadInitialized`), missing `cvta.param.u64` on `.param` `CUtensorMap` descriptors, invalid flat `NoSwizzle` GMMA descriptors (use `Xor32B`/`Xor64B`/`Xor128B`), or out-of-range `mapa` target rank / TMA multicast mask.
- **`sync`**: Ensure `bar.sync`, named warpgroup barriers (`bar.{arrive,sync} id, count` with `1 <= id < 16` matching exact warpgroup/warp active-thread partitions), `barrier.cluster`, and cross-rank `.sys` epoch barriers (`PeerMailbox` warp-parallel with exact `lane_var_id` match to `0 <= lane < W`, or `MulticastCounter`, with consistent CTA-injective `cta_coord` across `EpochLoad -> Arrive -> Wait -> StepEpochCommit`, CTA-uniform `fence.proxy.alias` strictly after `bar.sync 0`, and exit barrier / `TransportQuietSys` before `ret;`) match active participant counts and are never skipped by divergent early returns or branch guards; ensure `cp.async.wait_group` + `bar.sync`, dynamic N-stage `mbarrier` rings (`mbarrier.try_wait.parity` with uniform stage index, matching loop bounds across producer/consumer warpgroup roles, and `wgmma.wait_group 0` strictly before consumer `mbarrier.arrive` to avoid `MbarrierArriveBeforeWgmmaWait`), and `wgmma.{fence,commit_group,wait_group}` (with fresh `wgmma.fence` after waits or shared-memory ops) protect every shared-memory stage and accumulator read; ensure `fence.proxy.async.shared::cta` precedes TMA S2G reads; ensure single-lane init (`tid == 0` or `elect.sync`) guards `mbarrier.init.shared::cta.b64` with exact arrival counts and TX bytes; ensure `st.async.weak.shared::cluster` targets `dest_rank == mbar_dest_rank`; ensure `While`/`DoWhile` loops terminate without integer wraparound (`LoopTerminates`); ensure `griddepcontrol.wait` dominates every read and atomic RMW of `pdl_dependent` parameters.
- **`functional`**: Fix wrong index stride, dropped/corrupted lanes in warp reductions, missing `ClusterSlotMap` cross-CTA partial merge, mismatched `ldmatrix`/`stmatrix`/`mma`/`wgmma` fragment coordinates or GMMA swizzle/transpose modes, incomplete output tile coverage, `<= 2` `f32`-ULP literal precision drift (`SpecBasis`), or invalid online-softmax `m`/`l`/`o` recurrence.
- **`numerics`**: Declare tight `value_range` preconditions on `OpSpec` inputs for `require_finite` (`NonFiniteOutputStore`) and quantitative `ErrorTolerance` (`abs_tol`/`rel_tol` with `scale: "exact"` or `"magnitude"` for cancellation-heavy GEMM/reductions — noting Hopper FP8 `wgmma` `QGMMA` uses an FP22 `1+8+13` RZ accumulator with `u_out = 2^-13` and `C`/output FTZ, whereas Hopper warp-level FP8 `mma.sync` lowers to `2xHMMA+FADD.RN`); ensure `functional` runs whenever `ErrorTolerance` is set (`ToleranceRequiresFunctionalDomain` / `ToleranceUnverifiedDueToFunctional`); avoid float-predicate divergent control flow (`inexact_control` taint via `setp` + `@%p bra` / `selp` on approximate floats); guard denominators and logs (`div.rn`, `rsqrt`, `lg2`) strictly positive; widen accumulators to `min_acc_dtype`; avoid `max.NaN` and low-precision float atomics; and ensure shared-memory inputs come from Verus-verified regions (`verified_smem_regions`).

### 4. Compile Verified `.cubin` + `makos` `OpCandidate` / `FusePatternSpec`
Once `verify` returns `PASS`, emit the `.cubin` and `makos_opt::OpCandidate` atomically in one fail-closed command (`target_sm` comes solely from `launch.json`, and `module_name` defaults to `<entry>_<sha8>`):

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- compile \
  --ptx path/to/kernel.ptx \
  --spec path/to/spec.json \
  --launch path/to/launch.json \
  --out-cubin path/to/kernel.cubin \
  --out-candidate path/to/candidate.json \
  --op target_makos_op_name \
  --json
```

For multi-op fusion over a verified `makos` `StepGraph`:
```bash
# 1. Mechanically derive fused OpSpec + tamper-evident FusionPlan (auto-liveness + dim unification)
./script/verify exec cargo run --offline --locked -p verikernel-cli -- fuse-spec \
  --graph path/to/step_graph.json \
  --program forward \
  --ops op_a,op_b \
  --specs path/to/specs_dir \
  --fused-op fused_ab \
  --out-spec path/to/fused_spec.json \
  --out-plan path/to/fusion_plan.json \
  --json

# 2. Verify fused PTX under Dual-SMT and emit .cubin + .vkcert.json + FusePatternSpec / OptRecipe
./script/verify exec cargo run --offline --locked -p verikernel-cli -- compile \
  --ptx path/to/fused.ptx \
  --spec path/to/fused_spec.json \
  --launch path/to/fused_launch.json \
  --fusion-plan path/to/fusion_plan.json \
  --out-cubin path/to/fused.cubin \
  --out-fuse-pattern path/to/fuse_pattern.json \
  --out-recipe path/to/recipe.json \
  --json
```

### Partition one pure operator

For a two-kernel implementation of a single logical op, keep the source `OpSpec` immutable.
Use `verikernel::graph::partition_after` to inspect the derived interfaces before writing PTX.
Pass the cut value, optional storage dtypes, two PTX/launch pairs and an optional baseline graph
to `compile --partition`. Paths in the request resolve relative to the request file.

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- compile \
  --spec verikernel/corpus/flagship/residual_rmsnorm_bf16/spec.json \
  --partition templates/kernel/partition/request.json \
  --out-dir target/residual_rmsnorm_split --json
```

Use a fresh directory. Inspect both stage reports and the generated `OpPatch.locals` and launch arguments.
Preserve explicit casts and numerical budgets. An unsupported end-to-end tolerance gives `INCONCLUSIVE`.
See [VeriGraph partitioning](../../../docs/spec-and-semantics.md#verigraph-partitioning).

### Verify the delivered Step program

Run `verify --spec model.json --graph final.json --json` on the actual program with the
author's independent contract. Select `--program` for a graph with multiple Step programs.
Keep PTX and its spec and launch binding next to each cubin or supply `--evidence modules.json`.
Review the per-region math, named output budgets, state assumptions and module checks.
Use `--sample inputs.json` for a separate concrete comparison between PTX simulation
and the f64 model. Keep the sample result separate from the all-input bounds.
For repeated calls, request `--inductive` and review the common state relation,
input assumptions and each region's `state_transition` when present. Preserve
the one-step verdict if a repeated-call bound remains open.
For runnable examples and proof boundaries see [model verification](../../../docs/model-verification.md).

### 5. Run Repository Gates Before Committing
```bash
just check verikernel-dual
just audit verikernel
```

## Permanent Engineering Lessons (`lessons.md`)
Review the following regressions when changing model verification.
- [Lesson 56](../../../../lessons.md#56-swapped-inputs-across-verified-calls) covers per-call logical identity.
- [Lesson 57](../../../../lessons.md#57-hidden-history-updates) covers slot selection, preservation and loop-carried reads.
- [Lesson 58](../../../../lessons.md#58-explicit-rounding-and-intermediate-error) covers casts and branched error propagation.
- [Lesson 59](../../../../lessons.md#59-vacuous-dense-output-coverage) covers total inverse witnesses.
- [Lesson 60](../../../../lessons.md#60-json-rounding-of-bounds) covers binary64 contract round trips.
- [Lesson 61](../../../../lessons.md#61-positional-bindings-and-live-simulator-buffers) covers name permutations and live buffers during simulation.
- [Lesson 62](../../../../lessons.md#62-attention-after-a-rounded-residual) covers the difference between a missing proof and a failed sample.
- [Lesson 63](../../../../lessons.md#63-state-error-in-a-repeated-step) covers propagation of historical error into state updates and other outputs.

Consult [Lesson 55](../../../../lessons.md#55-equal-width-bf16-and-fp16-reinterpretation-across-kernel-boundaries)
when matching half-precision PTX conversions to buffer declarations. A 16-bit load or store
alone does not identify the encoding. Keep the format check independent of `require_finite`.

Consult `lessons.md` Lessons **24–30** and **32–42** before changing CFG lowering, Hopper/Blackwell MMA or TMA codegen, multi-warpgroup looped `mbarrier` rings, external `nvcc -O3` verification, SOTA warp-specialized kernels, or multi-GPU NVLink/NVSwitch device-side collectives (notably Lesson 34 on exact full-successor CFG post-dominators, Lesson 35 on symbolic `QF_UFNRA` catching CUDA epsilon drift missed by random sampling, Lesson 36 on N-stage ring wrap-parity toggles vs period-2 IV axioms and sibling warpgroup ring unification, Lesson 37 on two-consumer hardware TMA `Swizzle<B,4,3>` physical alignment and `.extern .shared` alignment preservation, Lesson 38 on Blackwell `regs * block_threads <= 65,536` / merge-free `setmaxnreg` CFG / `L2_PROMOTION_NONE` scale tensor maps, Lesson 39 on domain-verified affine quotients and Cartesian writer-grid coalescing, Lesson 40 on GQA-grouped reversed-Z LPT FlashAttention scheduling and live intra-tile causal masking, Lesson 41 on Hopper `multimem.st` typed `.v4.bf16x2`, CTA-uniform post-barrier `fence.proxy.alias`, CTA-injective sync channels, and wraparound-safe `spin_acquire_u32_at_least`, and Lesson 42 on guarded Euclidean `div_mod_const_guarded`, load-site `AuxTableLoad` bounds, N-D `ArrayReadOrigin`, mixed-radix `SiteShift` multi-site coverage, and symmetric `Multicast` `OpParam`s).
