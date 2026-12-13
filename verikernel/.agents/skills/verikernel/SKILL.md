---
name: verikernel
description: Author, formally verify, diagnose SMT witnesses for, and compile Blackwell sm_120a PTX kernels into verified makos OpCandidates using verikernel.
---

# verikernel — Coding Agent Workflow for Verified `sm_120a` PTX Kernels

Use this workflow whenever authoring, optimizing, or verifying a Blackwell (`sm_120` / `sm_120a`) PTX kernel for `makos`.

## Golden Rules

1. **PTX is the sole ground truth**: Never assume a kernel emitted by `verikernel-dsl` or an Agent is correct until `verikernel verify` exits `0` (`PASS`) under dual-SMT (`--solver dual`) across all 5 domains (`contract,memory,sync,functional,numerics`).
2. **Never edit `OpSpec` to make a buggy PTX pass**: `OpSpec` is the immutable mathematical specification. Fix the PTX (or `LaunchBinding` when tuning grid/block/SMEM/PDL/cluster parameters).
3. **Never skip `verikernel compile`**: `verikernel compile` unconditionally enforces full 5-domain dual-SMT verification, derives target SM solely from `launch.target_sm`, enforces zero `ptxas` register spills/stack frame across every entry and helper function, verifies static SMEM <= `launch.static_smem_bytes`, and stages `.cubin` + `OpCandidate` atomically so existing files are never modified on failure.
4. **Stay inside the canonical `sm_120a` subset**: Use `verikernel-dsl` primitives (`KernelBuilder`, `ExternSmemArena`, `SmemSlice`, `TensorMapHandle`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords` in `verikernel/dsl/src/`) or emit canonical PTX 8.7 (`sm_120a`). Never emit `sm_100a`-only instructions (`tcgen05` / 2-CTA MMA) for `sm_120`.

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
- **`contract`**: Fix `.target sm_120a`, `.entry` ABI / `arg_map` / `.param` bit-widths, writable buffer non-aliasing (`WritableBufferAlias`), `TensorMapBinding` (`interleave == "none"`, `box_dims`/`elem_strides`), block/grid dims, or `launch.json` `static_smem_bytes` / `cluster_ctas` / `pdl`.
- **`memory`**: Use the concrete `(ctaid, tid, dim)` witness to locate the out-of-bounds offset (`GlobalInBounds`), missing `slot != 0 && slot < n_slots` guard, 32-bit address truncation/wraparound (`U32OffsetNoOverflow` / `Int32AddressOverflow`; use `mul.wide` / `mad.wide`), global or shared access race (`GlobalAccessDisjoint` / `SharedAccessDisjoint`), uninitialized shared read (`SharedReadInitialized`), or out-of-range `mapa` target rank.
- **`sync`**: Ensure `bar.sync` and `barrier.cluster` are never skipped by divergent early returns or branch guards; ensure `cp.async.wait_group` + `bar.sync` separates stage writes from reads; ensure `fence.proxy.async.shared::cta` precedes TMA S2G reads; ensure single-lane init (`tid == 0` or `elect.sync`) guards `mbarrier.init.shared::cta.b64`; ensure `st.async.weak.shared::cluster` targets `dest_rank == mbar_dest_rank`; ensure `While`/`DoWhile` loops terminate without integer wraparound (`LoopTerminates`); ensure `griddepcontrol.wait` dominates every read and atomic RMW of `pdl_dependent` parameters.
- **`functional`**: Fix wrong index stride, dropped/corrupted lanes in warp reductions, missing `ClusterSlotMap` cross-CTA partial merge, mismatched `ldmatrix`/`mma` fragment coordinates, incomplete output tile coverage, `<= 2` `f32`-ULP literal precision drift (`SpecBasis`), or invalid online-softmax `m`/`l`/`o` recurrence.
- **`numerics`**: Declare tight `value_range` preconditions on `OpSpec` inputs for `require_finite` (`NonFiniteOutputStore`) and quantitative `ErrorTolerance` (`abs_tol`/`rel_tol` with `scale: "exact"` or `"magnitude"` for cancellation-heavy GEMM/reductions); ensure `functional` runs whenever `ErrorTolerance` is set (`ToleranceRequiresFunctionalDomain` / `ToleranceUnverifiedDueToFunctional`); avoid float-predicate divergent control flow (`inexact_control` taint via `setp` + `@%p bra` / `selp` on approximate floats); guard denominators and logs (`div.rn`, `rsqrt`, `lg2`) strictly positive; widen accumulators to `min_acc_dtype`; avoid `max.NaN` and low-precision float atomics; and ensure shared-memory inputs come from Verus-verified regions (`verified_smem_regions`).

### 4. Compile Verified `.cubin` + `makos` `OpCandidate`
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

### 5. Run Repository Gates Before Committing
```bash
just check verikernel-dual
just audit verikernel
```
