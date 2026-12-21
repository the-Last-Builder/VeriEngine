---
name: step-graph
description: StepGraph topology optimization, declarative OptRecipe authoring, shape-tiled `when` dispatch, multi-lane parallelism, PDL, and Profile manifest management.
---

# StepGraph Optimization Skill (`templates/step-graph/`)

**Read the compiler-verified wire schema reference first**:
- `veriengine/sdk/api/schemas.md` — Section 2 (`OptRecipe` / `GraphPass`), Section 3 (`ProfileManifest`), and Section 5 (embedded `StepGraph` IR wire types).

## Rebuild the checked starter

In the verify container run `python3 templates/kernel/build.py --template step --arch sm_120 --out-dir target/blobs` from the repository root. The checked `forward` step copies two branches of one input into disjoint halves of a shared vector. The final call adds corresponding FP32 elements. Each of 1 through 64 rows has 32 elements in [-4, 4]. Both copies and the merge use one warp per row. The builder checks each static shape and confirms identical entries, modules, arguments, blocks and grid specialization across the full domain.

Keep the two producers ahead of the merge. The optimization recipe derives a lane join from their shared workspace. After editing a launch, regenerate the frozen frames and run `verikernel verify-step` and `verikernel package-step` before profiling. Run `verikernel verify-step --manifest <original-step.json> --bundle <directory>` with the same pinned assembler to check that all referenced artifacts match the original submission. Schedule transformations and runtime input ranges still require the engine verifier and numerical gates.

## 1. Scope & Allowed Paths

Operate strictly within a step-graph optimization workspace (`recipes/`, `profiles/`, `graphs/`, and `splice_and_tile.py`). Never alter `veriengine/*` runtime internals, `vericache/*`, or model weight bindings. Every graph transformation MUST preserve `swap_graph` compatibility so `veriengine bench` and online runtime profile switching incur zero safetensors disk reads and preserve permanent VMM state-pool addresses.

## 2. Non-Negotiable `swap_graph` Compatibility Contract

A compiled `OptRecipe` or optimized `StepGraph` is `swap_graph`-compatible (`veriengine::step::verify_swap_graph_compatible`) if and only if it leaves the following identical to the reference graph:
- All `BufferKind::Weight` and `BufferKind::Staging` declarations (dtype, shape, `WeightOrigin`).
- All `StateDecl` declarations (`StateKind::{Paged, PerSeq}` geometry, export flag, and sharding).
- All `ProgramKind::Init` programs (and their referenced init ops/modules).

Only `ProgramKind::Step` programs, `Workspace` buffers, step `OpDecl` implementations, and step `ModuleDecl` kernel sets may change.

## 3. Declarative `OptRecipe` DSL

Compile and verify recipes with `veriengine verify --profile profiles/reference.toml --recipe recipes/optimize.toml --emit-graph graphs/optimized.json` (or validate without emitting via `veriengine verify --recipe recipes/optimize.toml`).

Supported passes (`[[passes]]`, tagged by `kind`, snake_case):
1. `replace_op`: splice an `OpPatch` (inline, `patch_path`, or `use_baseline = true`) onto an existing op.
2. `tile_op`: partition one op across contiguous disjoint inclusive `when` intervals (`min..=max`) over a dynamic `dim_param` (e.g., `tokens` or `seqs`).
3. `fuse_pattern`: replace contiguous `op_sequence` call spans inside `program` with `fused_op`, remapping call arguments (`source = "from_call"` or `source = "literal"`) and automatically pruning orphaned intermediate `Workspace` buffers.
4. `schedule_lanes`: assign selected calls (`by = "id"` or `by = "op_occurrence"`) to parallel lanes (`lane`) and set `auto_derive_after = true` so the compiler derives minimal transitive-reduced cross-lane `after` barriers from buffer/state/local hazards.
5. `set_pdl`: toggle Programmatic Dependent Launch (`pdl = true`) on targeted or all `Step` kernel launches (Hopper `sm_90a` / Blackwell `sm_120`).

## 4. End-to-End Optimization Loop

1. **Synthesize Traffic Pricing** (budget: <= 30 s):
   `veriengine workload --trace step_trace.jsonl --out workload.toml` (verifies `fidelity` self-check before benchmarking).
2. **Profile & Screen** (budget: <= 5 min):
   `veriengine bench --profile profiles/reference.toml --workload workload.toml --candidate c1.json --candidate c2.json --out-profile-analysis profile.json --json > bench.json`
   Inspect `profile.json` (`ProfileSummary`) for:
   - `op_hotspots`: dominant kernel time;
   - `top_bubbles` / `bubble_pct`: launch gaps addressable by CUDA Graph capture or `set_pdl`;
   - `fusion_candidates`: adjacent workspace-coupled calls ranked by estimated saved nanoseconds;
   - `parallel_opportunities`: independent `lane 0` branches eligible for `schedule_lanes`.
3. **Generate `when` Tiles**:
   `python3 splice_and_tile.py --bench-json bench.json --op <op_name> --candidate-map candidates.json --out recipes/tiled.toml` converts minimal DP `when_intervals` (including `baseline` fallback intervals via `use_baseline = true`) into a declarative `OptRecipe`.
4. **Compile, Verify & Gate** (budget: <= 5 min):
   - `veriengine verify --profile profiles/reference.toml --recipe recipes/optimize.toml --emit-graph graphs/optimized.json`
   - `veriengine verify --profile profiles/optimized.toml --check-artifacts --check-baselines`
   - `veriengine bench --profile profiles/reference.toml --recipe recipes/optimize.toml --workload workload.toml --export-table bench_table.json`
   - `veriengine logits check --profile profiles/optimized.toml` (frozen `.logits` gate)
   - On any numerical mismatch: `veriengine diff --profile-a profiles/reference.toml --profile-b profiles/optimized.toml` localizes the exact first diverging call via 64-byte write-set Span replay.

## 5. Five Non-Negotiable Engineering Rules

1. **Never split `when` intervals inside measurement noise**: trust `veriengine bench`'s exact DP interval solver rather than hand-tuning dozens of micro-buckets.
2. **Inspect `shape_gap_warning` before shipping**: any >2x unsampled shape jump must be covered either by `workload.toml` or `guard` tail checks.
3. **Keep collectives and `peer` accesses strictly on `lane 0`**: only local compute/memory branches may move onto `lane > 0`.
4. **One `target_sm` per repository**: keep `sm_90a` and `sm_120` profiles in separate hardware-specific model repositories so kernel binaries and tuning curves never silently cross architectures.
5. **Check `lessons.md` before debugging**: consult the **StepGraph** section of the repository root `lessons.md` (including Lessons 3, 5, 8, 9, 11, 15, 16, 19, 20, and 48 covering workspace aliasing, multi-lane hazards, `pdl = true` `cuBLASLt` `griddepcontrol.wait` requirements, 1-CTA vs multi-CTA cluster PDL trigger placement, extended smem / 16-CTA cluster opt-ins, sparse-MoE `when`-tiling crossovers, per-segment multi-bucket CUPTI analysis via `analyze_profile_segments`, and `StepBuilder::var_from_zero` 2-state flow-sensitive workspace initialization vs strictly unconditional `Io(Out)` buffers).
