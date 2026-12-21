---
name: kernel
description: Kernel authoring, certified VeriMath/VeriKernel/VeriGraph packaging, ABI checks and sandbox screening for VeriEngine model packages.
---

# Kernel Engineering Skill (`templates/kernel/`)

Start with the [generated authoring API](../../../../../verikernel/dsl/PUBLIC_API.rs) and [verification guide](../../../../../verikernel/docs/development.md). Use the pinned verify container. Every example entry is authored in Rust and checked before assembly.

**Read the compiler-verified wire schema reference first**:
- `veriengine/sdk/api/schemas.md` -- Section 1 (`OpCandidate` / `OpPatch`) and Section 4 (embedded `StepGraph` IR wire types: `ModuleDecl`, `LocalTempDecl`, `LaunchSpec`, `LaunchAction`, `KernelArg`, `DimExpr`).

## 1. Scope & Allowed Paths

Operate strictly within a single kernel workspace (cloned from `templates/kernel/` or inside an external `(model x hardware)` repository's `kernels/` directory). Never modify shared runtime internals (`veriengine/*` or `vericache/*`) from a kernel optimization task. If an operator requires a missing IR primitive or runtime capability, stop and report the contract gap.

## 2. ABI & Launch Contract

1. Use `.visible .entry` canonical PTX emitted by `verikernel::build`.
2. Match each entry's parameter order and byte sizes in `LaunchAction::Kernel.args`. Resolve each argument against the original `OpDecl.params` or `OpDecl.locals`.
   - Device pointers (`KernelArg::Slice` with `OpResource::Param` or `OpResource::Local`) pass as 8-byte pointers (with optional `byte_offset`).
   - Scalar expressions pass as `U32`, `I32`, `U64`, or `F32` via `KernelArg::Dim { expr, dtype }` or `KernelArg::Const(ScalarConst)`.
   - Struct arguments (`KernelArg::Pack(PackStruct)`) MUST use explicit C layout matching `PackStruct` alignment and padding.
   - TMA descriptors (`KernelArg::TensorMap(TensorMapDecl)`) are created and cached once per shape by the runtime.
3. **Architecture specificity**: Tag every `.cubin` module with its exact `target_sm` (`sm_90a` for Hopper WGMMA, `sm_120a` for Blackwell MMA / `sm_120` for non-MMA Blackwell kernels). Never deploy `sm_100a`-only instructions (`tcgen05` / 2-CTA clusters) onto `sm_120` or `sm_90a`.
4. **No dynamic GPU allocations**: Never call `malloc` / `cuMemAlloc` / device-side heap allocation inside kernels. Request temporary memory via `OpPatch.locals` (`LocalTempDecl`) so the runtime allocates it inside the static workspace arena.

## 3. Certified VeriKernel + VeriGraph Authoring Workflow

1. **Author one untouched mathematical contract (`verimath::#[function]`)**:
   - Declare exact input/output/persistent `InOut` shapes (`1D..4D`, concrete or symbolic `Dim`), value ranges, `null_slot_protected`, and numerical tolerances once using `verimath::#[function]` and freeze it to canonical `'S'` bytes (`verikernel_format::freeze_spec`).
   - Never loosen tolerances to make a kernel pass; match BF16/FP16 conversions to declared storage dtypes ([Lesson 55](../../../../../lessons.md#55-equal-width-bf16-and-fp16-reinterpretation-across-kernel-boundaries)) and preserve exact dyadic range endpoints ([Lesson 60](../../../../../lessons.md#60-json-rounding-of-bounds)).
2. **Extract cuts for multi-kernel graphs (`verimath_check::verigraph::extract_cut_spec`)**:
   - When realizing one reference contract across multiple kernels (separate ops, fused, or re-cut carrying live-out intermediates), extract exact cut `OpSpec`s from the untouched reference via `extract_cut_spec` so live-outs and `InOut` protections are derived mechanically.
3. **Author Typed PTX kernels (`verikernel::build`) + optional 3-primitive `Hints`**:
   - Implement each cut using lifetime-branded Typed PTX (`verikernel::build`), optionally attaching erasable advisory hints (`represents*`, `hint_reads_from`, `hint_track_at`). Removing, dropping, or mutating hints must leave `(S, P, L)` and emitted PTX bit-identical.
   - Freeze `(S, P, L)` frames (and optional canonical `'H'` hints via `Submission::hints_bytes()`).
4. **Certify & Package Zero-Spill `.cubin` + `OpCandidate` JSON**:
   - **Single kernel**:
     ```bash
     verikernel verify --spec frame.spec --program frame.prog --launch frame.launch [--hints frame.hints]
     python3 build.py --verikernel --spec frame.spec --program frame.prog --launch frame.launch \
       [--hints frame.hints] --target-op residual_add --out-dir blobs --candidate-out candidate.json
     ```
     (`build.py --verikernel` invokes `verikernel package`, which verifies `(S, P, L)` into an unforgeable `CheckedKernel`, assembles canonical PTX via `ptxas --warn-on-spills --warn-on-local-memory-usage --warning-as-error -v`, enforces `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`, writes content-addressed `blobs/<sha256>`, and emits schema-exact `candidate.json`.)
   - **Multi-cut `VeriGraph` (`CheckedGraph`)**:
     ```bash
     verikernel verify-graph --manifest graph.json [--json]
     python3 build.py --verikernel-graph --manifest graph.json --out-dir blobs
     ```
     (`verikernel verify-graph` / `verikernel package-graph` independently certifies every call kernel via `verikernel_check::verify`, proves graph decomposition + canonical cut-to-kernel binding via `verikernel_check::verify_certified_graph` -> `CheckedGraph`, and packages every call kernel into zero-spill `.cubin` + `OpCandidate` JSON artifacts.)
5. **Whole steps and the row examples**
   - From the repository root run `python3 templates/kernel/build.py --arch sm_120 --template residual --out-dir target/blobs`. This rebuilds the candidate. Select `--template step` for the starter graph. The author checks all 64 row counts independently. With `grid_from_axis` the checker re-encodes every substituted launch and verifies identical PTX. The builder copies the final CLI artifact byte for byte.
   - The residual launch reads two consecutive matrices from a single FP32 buffer. The projection starts at byte offset `tokens * 128`. Each input must be in [-4, 4]. The add has absolute error at most 2^-20. The kernel takes two pointers. Dimension parameter 2 controls the grid.
   - To inspect the original specialization tables and frames, run `cargo run --offline --locked --release --manifest-path templates/kernel/Cargo.toml -- step sm_120 target/rows` in a fresh directory. Run `verikernel verify-step --manifest target/rows/step.json --json` and `verikernel package-step --manifest target/rows/step.json --out-dir target/replay`. Set the engine artifact root to the bundle directory. It contains content-addressed cubins, a graph, per-operator candidates and a binding record.
   - Treat ptxas and the CUDA driver as part of the deployment trust boundary. The formal checker establishes the canonical PTX contract for inputs in the declared numerical domains. A digest binds the assembled bytes. It cannot prove the behavior of a toolchain or hardware.
6. **Downstream VeriEngine Gates**:
   - **Static & Local Gate** (budget: <= 2 min): Run `bash checks/pre_commit_gate.sh` (executes `checks/local_unit.py`) and `veriengine verify --candidate candidate.json`.
   - **Subprocess Sandbox Screen** (budget: <= 30 s): Run `veriengine sandbox --candidate candidate.json --timeout-secs 30`.
   - **In-Situ Benchmark & Numerical Gate** (budget: <= 5 min):
     - `veriengine bench --workload workload.toml --candidate candidate.json`
     - `veriengine logits check --profile profiles/optimized.toml --candidate candidate.json`
     - Localize any numerical drift via `veriengine diff --profile-a profiles/reference.toml --candidate candidate.json`.

## 4. Five Non-Negotiable Engineering Rules

1. **Always bound-check every thread** (`idx < count`, `t < tokens`, `d < hidden`) and verify non-aligned tail shapes (`1`, `3`, `17`, `max`) -- vectorized `float4` / `uint4` paths must fall back cleanly when alignment or count is not a multiple of the vector width.
2. **Respect `NULL_SLOT_ID == 0` and 4096 B physical VMM frame strides for state pools**: padding rows during CUDA Graph shape bucketing pass `slot == 0` (treat as strict no-op without writing state memory), and kernels indexing `PAGED_ARENA` or `PER_SEQ_ARENA` base pointers directly MUST stride physical page/slot IDs by `paged_frame_bytes()` / `per_seq_frame_bytes()` (4096 B aligned; see Lesson 46).
3. **Always gate performance in situ**: never promote a candidate based on isolated microbenchmarks; confirm weighted GPU-second improvement and tail guard safety via `veriengine bench`.
4. **Keep `candidate.json` self-contained and reproducible**: always record exact `provenance.repro_cmd` and content-addressed `sha256`.
5. **Check `lessons.md` before debugging**: consult the **Kernel** section of the repository root `lessons.md` (including Lessons 6, 7, 9, 11-14, 17, and 19-22 covering Blackwell `sm_120a` block-scaled MMA, extended smem/16-CTA cluster driver opt-ins, 1-CTA vs cluster PDL trigger placement, `pdl = true` after `cuBLASLt`, `ptxas` 64-bit pointer truncation inside unrolled multi-row loops, ITS sub-warp shuffle masks, SWA ring-buffer overwrite races, unscaled FP8 `__half2` overflow, divergent `__shfl_sync` ternaries, power-of-2 shared-memory bank conflicts, multi-sequence FA2 `r_in_seg` guards + native BF16 PV MMA, and CUDA 13.0 `L2::cache_hint` safety).
