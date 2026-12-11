---
name: step-graph
description: StepGraph topology optimization, declarative StepRecipe authoring, shape-tiled `when` dispatch, multi-lane parallelism, PDL, and Profile manifest management.
---

# StepGraph Optimization Skill (`templates/step-graph/`)

## 1. Scope & Allowed Paths

Operate strictly within a step-graph optimization workspace (`recipes/`, `profiles/`, `graphs/`, and `splice_and_tile.py`). Never alter `makos/*` runtime internals, `vericache/*`, or model weight bindings. Every graph transformation MUST preserve `swap_graph` compatibility so `makos bench` and online runtime profile switching incur zero safetensors disk reads and preserve permanent VMM state-pool addresses.

## 2. Non-Negotiable `swap_graph` Compatibility Contract

A compiled `StepRecipe` or optimized `StepGraph` is `swap_graph`-compatible if and only if it leaves the following identical to the reference graph:
- All `BufferKind::Weight` and `BufferKind::Source` declarations (dtype, size, `WeightBind`).
- All `StateDecl` declarations (`Paged` / `PerSeq` / `Fixed` geometry and sharding).
- All `ProgramKind::Derive` and `ProgramKind::Once` programs.

Only `Step` programs, `Workspace` buffers, `OpDecl` implementations, and `ModuleDecl` kernel sets may change.

## 3. Declarative `StepRecipe` DSL

Compile recipes with `makos recipe --profile profiles/reference.toml --recipe recipes/optimize.toml --out graphs/optimized.json` or validate directly via `makos verify --recipe recipes/optimize.toml`.

Supported transforms (`[[transforms]]`):
1. `replace_op`: splice a `Candidate` (inline or external `candidate_path`) onto an existing op.
2. `tile_when`: partition one op across contiguous disjoint inclusive `when` intervals (`min..=max`) over a dynamic shape variable (e.g. `tokens` or `seqs`).
3. `fuse_pattern`: replace contiguous `op_sequence` call spans with a fused op, remapping call arguments (`source = "from_call"` or `source = "literal"`) and automatically pruning orphaned intermediate `Workspace` buffers.
4. `parallel_lanes`: assign independent calls to non-zero lanes (`lane_assignments = { "<call_idx>" = <lane> }`) and set `auto_derive_after = true` so the compiler derives minimal transitive-reduced cross-lane `after` barriers from buffer/state/scratch hazards.
5. `set_pdl`: toggle Programmatic Dependent Launch (`pdl = true`) on targeted or all `Step` kernels (Hopper `sm_90a` / Blackwell `sm_120`).

## 4. End-to-End Optimization Loop

1. **Synthesize Traffic Pricing** (budget: <= 30 s):
   `makos workload --trace step_trace.parquet --out workload.toml` (verifies `fidelity` self-check before benchmarking).
2. **Profile & Screen** (budget: <= 5 min):
   `makos bench --profile profiles/reference.toml --workload workload.toml --candidate c1.json --candidate c2.json --out-profile-analysis profile.json --json > bench.json`
   Inspect `profile.json` for:
   - `op_hotspots`: dominant kernel time;
   - `top_bubbles` / `bubble_pct`: launch gaps addressable by CUDA Graph capture or `set_pdl`;
   - `fusion_candidates`: adjacent workspace-coupled calls ranked by estimated saved nanoseconds;
   - `parallel_opportunities`: independent `lane 0` branches eligible for `parallel_lanes`.
3. **Generate `when` Tiles**:
   `python3 splice_and_tile.py --bench-json bench.json --op <op_name> --candidate-map candidates.json --out recipes/tiled.toml` converts minimal DP `when_intervals` (including `baseline` fallback intervals via `use_baseline = true`) into a declarative `StepRecipe`.
4. **Compile, Verify & Gate** (budget: <= 5 min):
   - `makos recipe --profile profiles/reference.toml --recipe recipes/optimize.toml --out graphs/optimized.json`
   - `makos verify --profile profiles/optimized.toml --check-artifacts --check-baselines`
   - `makos bench --profile profiles/reference.toml --recipe recipes/optimize.toml --workload workload.toml --export-table bench_table.json`
   - `makos test --profile profiles/optimized.toml` (frozen `e2e-logits` gate)
   - On any numerical mismatch: `makos diff --profile-a profiles/reference.toml --profile-b profiles/optimized.toml` localizes the exact first diverging call via 64-byte write-set Span replay.

## 5. Five Non-Negotiable Engineering Rules

1. **Never split `when` intervals inside measurement noise**: trust `makos bench`'s exact DP interval solver rather than hand-tuning dozens of micro-buckets.
2. **Inspect `shape_gap_warning` before shipping**: any >2x unsampled shape jump must be covered either by `workload.toml` or `guard` tail checks.
3. **Keep collectives and `peer` accesses strictly on `lane 0`**: only local compute/memory branches may move onto `lane > 0`.
4. **One `target_sm` per repository**: keep `sm_90a` and `sm_120` profiles in separate hardware-specific model repositories so kernel binaries and tuning curves never silently cross architectures.
5. **Check `lessons.md` before debugging**: consult the **StepGraph** section of the repository root `lessons.md` (including Lessons 3, 5, 8, 9, 11, 15, 16, 19, and 20 covering workspace aliasing, multi-lane hazards, `pdl = true` `cuBLASLt` `griddepcontrol.wait` requirements, 1-CTA vs multi-CTA cluster PDL trigger placement, extended smem / 16-CTA cluster opt-ins, sparse-MoE `when`-tiling crossovers, and per-segment multi-bucket CUPTI analysis via `analyze_profile_segments`).
