# Model Package Onboarding Skill

This skill guides standalone model package authoring using the `makos` shared runtime contracts (`makos-pool`, `makos-step`, `makos-contract`, `makos-cuda`) without reading shared-core internal implementations.

---

## Mandatory Engineering Redlines (Read First)

1. **Correctness before speed**: Start with conservative, clean ops (prefer `ExternOp::CublasLtGemm` and simple verified `.cubin` kernels). Defer fusion, `when`-range tiling, and multi-lane tuning to downstream kernel/step optimization.
2. **Pass pure-CPU verification before touching GPU weights**: Every change to `state.rs`, `weights.rs`, or `steps.rs` must first pass `makos_step::verify`, `ProjectedDriver::from_verified`, and pure-CPU `Pool` tests (`<5s`) before loading gigabytes of weights on GPU.
3. **Verify numerical alignment before freezing any baseline**: Run exact oracle or HuggingFace PyTorch Eager GPU parity checks before recording any reference logits baseline.
4. **Never mutate a frozen reference baseline**: Once recorded, lock the reference baseline SHA-256 in `profiles/reference.toml`.
5. **Respect multi-GPU anti-rework constraints from day one**:
   - Declare all persistent state strictly through `StateSpec` (`Paged` / `PerSeq` / `Fixed`) so `makos-cuda` allocates permanent fixed-address CUDA VMM pools;
   - Use group-sharded `WeightBind` (`Tensor { shard }`, `Concat`, `Interleave`, `ByGroup`) directly against HuggingFace `.safetensors` directories with zero offline weight conversion;
   - Keep every `StepGraph` 100% pure GPU (compute host-side metadata in `ModelPackage::plan_step` before calling `Engine::enqueue` / `Engine::synchronize`);
   - Tag every compiled `.cubin` / `.nv_fatbin` artifact with its exact `target_sm` (never deploy `sm_100a`-only binaries onto `sm_120`).

---

## Standard Package Layout

```text
my-model-sm120/
├── Cargo.toml                           # Depends only on public makos-{pool,step,contract,cuda} SDKs
├── src/
│   ├── config.rs                        # Model config JSON parser + Capabilities
│   ├── weights.rs                       # Declarative WeightBind plan (zero offline conversion)
│   ├── state.rs                         # Opaque StateSpec (Paged / PerSeq / Fixed) declarations
│   ├── steps.rs                         # StepBuilder reference StepGraph + dynamic plan_step
│   ├── oracle.rs                        # Optional small exact oracle (included for Toy reference)
│   └── lib.rs                           # Implements makos_contract::ModelPackage
├── kernels/
│   ├── *.cu                             # Minimal device kernels compiled for exact target_sm
│   └── build_kernels.sh                 # Builds .cubin / .so (.nv_fatbin) + SHA-256 manifest
├── profiles/
│   ├── reference.toml                   # Conservative reference profile configuration
│   └── optimized.toml                   # Active optimization profile (initially tracks reference)
└── bringup/
    └── pre_commit_gate.sh               # Automated CPU verify + GPU verification gate
```

---

## Expected Time Budgets

| Stage | Command | Typical Duration |
|---|---|---|
| Pure-CPU static verification, role projection, `Pool` & `SimScheduler` tests | `cargo test --lib` | `< 5s` |
| Kernel compilation for active GPU `target_sm` | `kernels/build_kernels.sh <target_sm>` | `5–15s` |
| Toy GPU gate (`eager` == `CUDA Graph`, `load_over` 0-disk-read hot swap, `VeriCache` 1-hop H2D SHA-256 roundtrip) | `cargo test --test gpu_toy -- --nocapture` | `10–30s` |

---

## Implementing `ModelPackage`

1. **`config.rs`**: Parse model configuration and return explicit `Capabilities` (unsupported features such as non-greedy sampling or `logit_mask` are rejected cleanly upstream).
2. **`state.rs`**: Register opaque byte sizes via `StateSpec::Paged`, `StateSpec::PerSeq`, or `StateSpec::Fixed`. If the model declares any `PerSeq` state, checkpoints may only be reused at exact `History::Boundary` token positions.
3. **`weights.rs`**: Map HuggingFace `.safetensors` tensors with `WeightBind`. Use `BufferKind::Source` + `ProgramKind::Derive` for load-time weight transforms (temporary `Source` buffers are freed immediately after `Derive`) and `ProgramKind::Once` for GPU-initialized constant tables. Keep `Derive`/`Once` kernels in a dedicated init module separate from step kernels so step-kernel rebuilds remain `load_over`-compatible.
4. **`steps.rs`**: Build `StepGraph` via `StepBuilder` with semantic `InputRole`, `OutputRole`, and `BatchRole` annotations so `ProjectedDriver::from_verified` requires zero hardcoded names. Keep dynamic control flow inside `plan_step`, and prefer `Engine::stage_input_handle` / `Engine::stage_input` for zero-stall async input staging ahead of `Engine::enqueue`.
5. **Hot Reload (`load_over`) & Transfers**: Keep resident `Weight`, `StateDecl`, and init (`Derive`/`Once`) declarations unchanged across kernel/step optimizations so `Engine::load_over` swaps kernels at step boundaries with identical weight device pointers and zero disk reads. Use `Engine::resident_arc()` with `ResidentResources::with_pinned_vericache_host_slab` for scoped, unwind-safe 1-hop `VeriCache` DMA alongside compute steps, and `Engine::refresh_weights_in_place` for RL weight updates on models with `Derive` weights.
