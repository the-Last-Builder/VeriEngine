# Trusted Computing Base (TCB) & Audit Gates

`verikernel` mirrors `VeriCache`'s verification discipline: all formal proofs inside `verikernel-core` are cross-verified under both **Z3 4.16.0** and **CVC5 1.3.4** with `--no-cheating`, guarded by 7 `tree-sitter-verus` `ast-grep` rules and a fail-closed TCB and DAG audit script (`scripts/audit-tcb.sh`).

## What Is Formally Verified in `verikernel-core` (300 Verified, 0 Errors)

`verikernel-core` (`verikernel/core/src/`) has direct normal dependency `vstd` only, with zero `unsafe`, zero FFI, zero `#[verifier::external_body]`, zero `assume`/`admit`, and zero `build.rs`. Its four modules prove:

- **`ir.rs`**: Structured Canonical-PTX IR (`CoreProgram`, `CoreStmt`, `CoreInst` including N-D `GlobalLoadNd`/`GlobalStoreNd` and 4-operand `CpAsync` `src_guard`, `LaunchContract`, `BufferContract`, `SharedRegionContract`, `TensorMapContract`, `AtomicOp`, `AtomicScope`, `TmaGlobalSpan`, `LinearExpr`, `LinearCmp`, `LoopKind::{While, DoWhile}`, `LoopBound`, `SharedWriteSpec`, `SharedHazardKind`, `ArithObligation` including `GlobalInBoundsNd` and `Int32AddressOverflow`, `SwizzleKind`, `MmaKind`, `CheckDomain`, `ViolationKind`) and structural helper lemmas (`structural_eq`, `subst_affine`).
- **`swizzle.rs`**: Machine-checked 2D tile flattening bounds, 2D-to-1D slice disjointness (`lemma_2d_slice_disjoint_implies_linear_disjoint`), and shared-memory swizzle bijectivity and bank-conflict freedom proofs for `SwizzleKind::{Linear, Pad16B, Xor32B, Xor64B, Xor128B}`.
- **`lifting.rs`**: Machine-checked semantic lifting lemmas covering:
  - ITS sub-warp shuffle lane closure (`shfl.sync` mask invariance);
  - `m16n8` Tensor Core MMA `(lane, reg) -> (row, col)` bijectivity;
  - Blackwell `sm_120a` block-scaled NVFP4 (`scale_vec::4X`, `ue4m3`) and MXFP8 (`scale_vec::1X`, `ue8m0` including `raw = 0 -> 2^-127`) scale-factor lane coverage;
  - Accumulator minimum-width dtype policy;
  - Online-softmax inductive step soundness (`lemma_online_softmax_step_sound`);
  - Pre-tested (`While`) and bottom-tested (`DoWhile`) counted loop finite termination and integer non-wraparound soundness (`lemma_loop_bound_terminates`, `lemma_do_while_body_guard_sound`).
- **`checker.rs`**: Verus-verified verification-condition generator (`emit_verified_obligations`, `check_inst`, `check_loop_termination`, and footprint-driven MAY/MUST `AbstractState` phase tracking) whose Verus postconditions prove `launch_contract_valid(launch)` on `emit_verified_obligations` and exact per-instruction obligation payload fidelity (`inst_emits_exact_payloads`) on `check_inst` (covering 2D and N-D global/shared bounds `GlobalInBounds2D`/`GlobalInBoundsNd`, 32-bit step non-wraparound `Int32AddressOverflow`, grid-wide global WAW/RAW/WAR `GlobalAccessDisjoint` with commutative atomic scope checks, fail-closed `IncompatibleGlobalView` rejection on mixed writable global views, TMA 16B alignment `TmaAligned`, N-D `GlobalBoxInBounds` and `GlobalBoxDisjoint`, `ClusterRankInBounds` for `mapa` and cluster transfers, async proxy fence visibility, `bulk_group` / `bulk_group.read` lifecycle, `sm_100a`-only TMA rejection, null-slot protection, footprint-driven pairwise shared access disjointness `SharedAccessDisjoint` across static and sliced `extern .shared` arenas, byte-accurate shared must-initialization `SharedReadInitialized`, uniform barriers, `2..=4`-stage `cp.async` ring-buffer stage protection and 4-operand `src_guard` bounds relaxation, `mbarrier` init/expect-tx/wait ordering, `While`/`DoWhile` loop termination `LoopTerminates`, ITS shuffle masks, and PDL wait dominance).

## Mechanically Enforced AST & Isolation Audits

`just audit verikernel` executes two sequential fail-closed gates:

### 1. `tree-sitter-verus` `ast-grep` Rules (`verikernel/rules/`)

All 7 rules carry positive/negative regression unit tests (`ast-grep test --custom-languages allow --skip-snapshot-tests`) and scan `core/src` with **zero exclusions**:

| Rule | Enforces |
|---|---|
| `no-assume-admit-truncate` | Forbids `assume(...)`, `admit()`, and `truncate` proof shortcuts inside `core/src` |
| `no-external-escape` | Forbids `external_type_specification`, `external_fn_specification`, and `external` escape hatches inside `core/src` |
| `no-external-body` | Forbids `#[verifier::external_body]` inside `core/src` |
| `no-unsafe` | Forbids `unsafe` blocks, functions, traits, and impls across all 4 crates (`core`, `verifier`, `dsl`, `cli`) and their tests/examples/benches |
| `no-unverified-code` | Forbids executable items outside `verus!`, runtime-only `cfg(not(verus_only))` items, `macro_rules!`, and `include!` / `include_str!` / `include_bytes!` inside `core/src` |
| `no-panicking-stubs` | Forbids `todo!`, `unimplemented!`, `panic!`, `unreachable!`, `.unwrap()`, `.unwrap_err()`, and `.expect(...)` outside `#[cfg(test)]` inside `core/src` |
| `no-allow-disallowed-lint` | Forbids `allow`/`expect`/`warn` attributes suppressing `clippy::disallowed_types`, `clippy::disallowed_methods`, `clippy::style`, `clippy::restriction`, `clippy::all`, or `warnings` across all 4 crates and their tests/examples/benches |

### 2. Fail-Closed TCB & 4-Crate DAG Audit (`verikernel/scripts/audit-tcb.sh`)

1. **Zero FFI Rust files**: `0` `*ffi*.rs` files anywhere under `verikernel/`.
2. **Zero native code in Rust crates**: `0` `.c`/`.h`/`.cc`/`.cpp`/`.cu`/`.s`/`.S` files inside `core/`, `verifier/`, `dsl/`, or `cli/` (external hardware validation harnesses live strictly in `scripts/`).
3. **Zero build scripts**: `0` `build.rs` files and `0` custom `build = ...` keys in any `Cargo.toml`.
4. **4-Crate Cargo DAG enforcement (`cargo tree --offline --locked`)**:
   - `verikernel-dsl`: empty `[dependencies]`/`[dev-dependencies]`/`[build-dependencies]`/`[target.*]` in TOML AND `cargo tree --edges all` contains solely `verikernel-dsl`.
   - `verikernel-core`: `--edges normal --depth 1` contains solely `verikernel-core` + `vstd`; full `--edges normal` forbids `makos-*`, `vericache*`, `serde*`, `toml`, `rand`, `getrandom`, `cuda*`, `cudarc`, `libc`, `verikernel-dsl`, `verikernel-cli`.
   - `verikernel`: `--edges normal` forbids `verikernel-dsl`, `verikernel-cli`, `makos-*`, `vericache*`, `toml`, `cuda*`, `cudarc`, `rand`, `getrandom`.
   - `verikernel-cli`: `--edges normal` forbids `verikernel-dsl`, `makos-cuda`, `makos-runtime`, `makos-pool`, `makos-serve`, `vericache*`, `cuda*`, `cudarc`, `rand`, `getrandom`.
5. **Mandatory crate-level lint attributes**: Every target root (`src/lib.rs`, `src/main.rs`, `src/bin/*.rs`) and every recursive `.rs` file under `tests/`, `examples/`, and `benches/` across all 4 crates must declare `#![forbid(unsafe_code)]` and `#![deny(clippy::disallowed_types, clippy::disallowed_methods)]`.
6. **Determinism (`clippy.toml`) & Formatting (`Justfile`)**: `HashMap`, `HashSet`, and `RandomState` are banned in all 4 crates; `SystemTime` and `Instant` are banned in `core`, `verifier`, and `dsl` (permitted solely at the `verikernel-cli` edge for structured duration reporting). `just check verikernel` enforces both `verusfmt --check` on `core/src` and `cargo fmt -- --check` across `verifier`, `dsl`, and `cli`.
7. **Kernel-neutral & model-neutral discipline**: Mechanically scans `core/`, `verifier/`, `dsl/`, `cli/`, `corpus/`, `docs/`, and `scripts/` to reject concrete model names or external harvest identifiers, keeping the verifier strictly general and model-agnostic.

## Honest End-to-End Trust Boundary

Formal verification is only as credible as its stated trust assumptions. Beyond the Zero-TCB `verikernel-core` proofs, end-to-end correctness relies on:

1. **PTX parser, normalizer, ABI resolver, and lowering (`verikernel/verifier/src/ptx/`)**: Unverified pure-CPU Rust code. Mitigated by fail-closed normalization and lowering (unrecognized instructions/modifiers/types, recursive/indirect `.func` calls, and uninitialized module data declarations are rejected), single-source `resolve_entry_params` shared between `lower_entry_to_core` and `makos_adapter`, unit tests, optional external real-`nvcc` PTX regression gating (`VERIKERNEL_EXTERNAL_PTX_PATH`), 19 negative flagship mutations, and the 38-pair red/blue adversarial corpus (46 total corpus `OpSpec`s).
2. **Hardware numerics, CFG `numerics`, simulator, and symbolic `functional` verifiers (`verikernel/verifier/src/{hw_numerics,sim,verify}/`)**: Unverified pure-CPU Rust code. Mitigated by sharing a single outward-capped 96-bit dyadic arithmetic & silicon-calibrated `hw_numerics` module (`ulp_f32_envelope`, `mma_step_error`, `mma_subnormal_anchor_abs`, `round_error`, `dy_log2_e_bounds`, `dy_ln_2_bounds`) between the simulator and static interval/error-envelope verifier, gating shared-memory interval propagation strictly on Verus-proved `verified_smem_regions`, gating quantitative `ErrorTolerance` certification fail-closed on `Domain::Functional` equivalence (`VerifiedOutputEquiv`, `<= 2` `f32`-ULP `SpecBasis` enclosures, and `magnitude_dual` non-inflation), tainting `inexact_control` on divergent float-predicate branches, failing closed on unconverged fixed points or representation mismatches, discharging coverage (`QF_LIA`), cross-thread shared initialization (constructive Euclidean `QF_LIA` / Presburger `LIA`), Tier-2 purified `QF_LIA -> QF_UFNRA` algebraic equivalence & magnitude inequality (with deterministic concrete `f64` counterexample validation), and online-softmax recurrences (`QF_UFNRA`) through dual-SMT (`Z3 ∧ CVC5`), enforcing non-aliasing buffer/scalar boundaries in `simulate_grid` (`SimErrorKind::ParameterAlias`), cross-checking every statically certified `ErrorTolerance` kernel differentially via `simulate_grid` vs `eval_op_spec_with_magnitude` (`tests/numerics_error_bounds.rs`), and cross-checking every flagship kernel against both `eval_op_spec` and real `sm_120` silicon outputs.
3. **External SMT solvers (`z3`, `cvc5`)**: Mitigated by requiring both independent solvers to prove `unsat` (`SolverMode::Dual`), mandatory preamble satisfiability guards, and strict `1 + N` status-line/exit-code verification.
4. **NVIDIA `ptxas` (`sm_120` / `sm_120a`) & Blackwell GPU hardware**: Mitigated by 0-ULP silicon micro-kernel & HPEC Tensor Core calibration (`tests/silicon_calibration.rs`: 23/23 kernels and 512/512 HPEC cases bit-exact, plus 11/11 SFU envelopes) and SHA-256-pinned full-buffer flagship hardware validation (`tests/flagship_silicon_report.rs`: 0-ULP bit-exact on all `F32` flagships).
5. **Hardware report freshness**: `tests/data/sm120_flagship_hw_report.json` stores SHA-256 digests of every flagship `kernel.ptx`, `spec.json`, `launch.json`, and the canonical validation input bundle; `flagship_silicon_report.rs` recomputes all digests on every CPU test run and fails closed on any drift.
