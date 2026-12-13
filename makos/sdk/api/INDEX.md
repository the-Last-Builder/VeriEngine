<!-- AUTO-GENERATED ROLE-SCOPED API INDEX — DO NOT EDIT MANUALLY. -->
<!-- Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON. -->

# Makos Public API Index (Role-Scoped Agent Reference)

Read only the compiler-verified interface file(s) for your role instead of browsing
internal crate sources. Every header strips implementation bodies, enforces strict
type-closure and doc-hygiene invariants, and is verified byte-for-byte in CI via
`just audit api`.

| Agent Role | Reference File | Crate / Features | Root Entrypoints | Modules (Items) | Lines | Surface Units |
|---|---|---|---|---|---:|---:|
| Model Package Author | [model.rs](model.rs) | `makos` (default pure-CPU) | `StepBuilder`, `verify`, `WeightBindings`, `ModelPackage`, `ServingBindings` | root (3), `step` (37), `weights` (6), `model` (16) | 897 | 361 |
| Scheduling & Cache Policy Author | [policy.rs](policy.rs) | `makos` (default pure-CPU) | `Scheduler`, `ExecutionBackend`, `RequestLedger`, `BaselineScheduler` | `policy` (32) | 483 | 200 |
| Edge CLI & Serving Integrator | [edge.rs](edge.rs) | `makos` (`features = ["cli", "serve"]`) | `run_cli_with_bundle`, `ModelRuntimeBundle`, `run_serve_cli`, `TextFrontend` | `app` (7), `serve` (11) | 244 | 98 |
| Kernel & Step-Graph Optimization Author | [schemas.md](schemas.md) | JSON/TOML wire schemas | `OpCandidate`, `OpPatch`, `OptRecipe`, `GraphPass`, `ProfileManifest` | 4 sections (39 types) | 446 | — |
| Kernel Blackwell PTX eDSL Author | [verikernel/dsl/PUBLIC_API.rs](../../../verikernel/dsl/PUBLIC_API.rs) | `verikernel-dsl` (zero-dep pure-`std`) | `KernelBuilder`, `ExternSmemArena`, `Mbarrier`, `SwizzledTile`, `MmaAcc` | flat root (see file) | — | — |
| Policy Simulation & Replay Tester | [sim.rs](../../testing/api/sim.rs) | `makos-testing` (default pure-CPU, `[dev-dependencies]`) | `run_trace_replay`, `run_scheduler_property_suite`, `SimScheduler`, `SafetensorsDir` | `sim` (25) | 346 | 159 |
| CPU Verification, Pool, Opt & Bench Tester | [cpu.rs](../../testing/api/cpu.rs) | `makos-testing` (default pure-CPU, `[dev-dependencies]`) | `Pool`, `apply_patch`, `compile_recipe`, `evaluate_logits`, `run_span_diff`, `run_bench_suite` | `pool` (21), `opt` (36), `verify` (37), `bench` (26) | 1379 | 627 |
| GPU Integration, Whitebox & Serve Tester | [gpu.rs](../../testing/api/gpu.rs) | `makos-testing` (`features = ["gpu", "serve"]`, `[dev-dependencies]`) | `GpuModelRunner`, `spawn_gpu_scheduler`, `Engine`, `CacheSession`, `start_server_on_addr` | `gpu` (20), `whitebox` (24), `serve` (3) | 748 | 282 |

- **Production SDK surface (`makos`)**: `659` surface units across `model.rs` (897 lines), `policy.rs` (483 lines), and `edge.rs` (244 lines).
- **Dev-only Testing surface (`makos-testing`)**: `1068` surface units across `sim.rs` (346 lines), `cpu.rs` (1379 lines), and `gpu.rs` (748 lines).
- **Surface unit definition**: `top_level_items + pub_methods_and_trait_fns + pub_struct_fields + enum_variants` (monotonically locked in `makos/scripts/metrics_baseline.json`).
