---
name: verikernel
description: Inspect frozen VeriKernel inputs, author PTX with the optional tools, and review the VeriKernel specification and trust boundary.
---

# VeriKernel workflow

Read the [architecture](../../../docs/architecture.md) before changing a specification or proof, the [OpSpec semantics](../../../docs/opspec-semantics.md) before changing math freezing, and the [authoring API](../../../../tools/ptx-dsl/PUBLIC_API.rs) before writing a kernel. Run commands from the repository root using the pinned containers (`just` recipes or `./script/verify`), not host toolchains.

## Inspect inputs

The only public CLI subcommand is `inspect`:

```bash
./script/verify exec bash -lc '
  cargo run --offline --locked -p verikernel-cli -- inspect \
    --ptx kernels/copy.ptx --math kernels/copy.rs \
    --spec kernels/copy.spec.json --launch kernels/copy.launch.json
'
```

The exact accepted example files are in [development](../../../docs/development.md#inspect-command). `inspect` reads the four files, freezes the Rust math and manifest into an immutable `OpSpec`, binds the ordered pointer parameters in the launch JSON, parses the straight-line PTX subset, and prints `INSPECT ONLY · not verified` to stdout. It is read-only, writes no files, exits 2 on input errors and never prints a verdict token.

Inspection is not verification or approval. It proves no obligation, issues no authorization, invokes no assembler, produces no cubin or attestation and emits no VeriEngine candidate. The current inspection subset is deliberately narrow: two F32 buffers (including `Matrix` examples; only the separate satisfaction predicate requires rank one), no declared dimensions or scalars, block and grid `[1,1,1]`, target `sm_90a` or `sm_120a`, matching PTX header/entry/parameter order, and only `ld.param.u64`, `ld.global.f32`, `st.global.f32` followed by one `ret`. Keep the manifest and Rust math independent of the implementation; do not relax tolerances or restrict the input domain to make an input appear acceptable.

## Author PTX with `tools/ptx-dsl`

Prefer the [zero-dependency Rust builder](../../../../tools/ptx-dsl/README.md) and `finish_with_hints()` for new kernels. This returns the same PTX and static shared byte count as `finish()` plus optional untrusted JSON captured during index, address, guard and loop expansion. Do not write proofs or hints by hand. `inspect` does not read the JSON. Any consumer must rematch the provisional rows against final PTX and check all obligations independently.

In the DSL's `vector_copy` example, `global_index_1d(33)` computes the low 32 bits of `%ctaid.x * 33 + %tid.x`. Check the explicit stride against the launch and rule out wrap and duplicate indices independently. `global_addr_1d` widens only the resulting index. Neither the example's multi-thread launch nor its indexed PTX is supported by `inspect`.

Use `if_then` when the else arm has no instructions. An explicit empty `if_else` still emits two labels and a branch over the else arm. Avoid `L_` symbols and compare complete bytes, not just the [control-flow labels](../../../../tools/ptx-dsl/README.md#control-flow-labels).

`KernelBuilder::new`, `new_sm90` and `new_sm90a` select the entry and target. `declare_shared(name, align, elem_type, count)` derives element width from the PTX type (`b8`, `b16`, `b32`, `u32`, `f32`, `b64`) and checks products, alignment and cumulative footprint before mutating the builder; it returns `Result`, as do `Mbarrier::declare` and `SwizzledTile::declare`. Handle errors even for unused symbols. Do not trust builder metadata for launch binding; write the launch JSON from the intended contract.

`PUBLIC_API.rs` is generated from rustdoc JSON. Do not edit it by hand: regenerate with `just audit sync-api` and verify with `just audit api` (or use [tools/ptx-dsl/gen_dsl_api.py](../../../../tools/ptx-dsl/gen_dsl_api.py) directly).

## Reviewing changes

- `spec_model`, `hardware_numerics` and `ptx_semantics` are human-audited declarative crates: only data, pure `spec fn`s, `proof fn`s and ghost declarations, with no executable `fn` even under `cfg`. Keep executable helpers and their refinement proofs in `certified`; keep hardware profiles selected by `TargetArch`, never by caller input.
- `certified` contains Verus-verified algorithms and structural `lower_ptx`/`encode_ptx`. Exported entrypoints must not require caller-supplied preconditions; `encode_ptx` proves structural emittability, label/branch correspondence and exact PTX 8.7 bytes, not operator correctness or authorization to assemble.
- For [counted loops](../../../docs/architecture.md#counted-loop-execution), prove the header state, positive step, non-wrapping final index and progress through each entered body. The exact step count is not a bound on body work or proof of permitted accesses.
- Call `bind_ptx` once for the launch, program and complete canonical PTX. Distinguish a structural error from `Ok(None)` (byte mismatch). Reuse the owned `BoundPtx` for each `find_access` query; `None` here means only that the indexed F32 triple is absent. Keep the `rep` relation to the original inputs and fix `AccessQuery` independently. Optional `&[[u32; 6]]` candidates are not DSL JSON; skip batches over 64 and retain a full fallback scan. Use `lemma_access_at_steps` only at a reached site with matching register counts, a well-formed state and initialized base and index. Account for wrapping, faults, permissions and coverage separately.
- `cli` is a thin, untrusted input and I/O layer. Keep `serde_json` `float_roundtrip`, the pinned `syn` feature set (`full,parsing`, default features off), directed range/tolerance conversion, and deterministic diagnostics. Never add a false verdict or an authorization/compile/attestation route.
- In verified crates, keep imports, re-exports and types unconditional. Use qualified proof names or unconditional module globs when ordinary Rust erases a proof, and ghost types for proof-only data. Only the two private verification suites in `certified/src/lib.rs` may use `#[cfg(verus_only)]`. Keep CPU tests in private inline `#[cfg(test)] mod tests` without nested modules or Verus code.
- No proof shortcuts: do not add assumptions, admissions, `external_body`, `unsafe`, panicking stubs or lint suppressions. Do not delete tests of retained behavior, change tolerances, or add compatibility shims for removed interfaces.
- `kernel_satisfies_spec` in `ptx_semantics/src/satisfaction.rs` is an independent single-thread F32 proposition, not a checker theorem. The floating arithmetic subset is `add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `fma.rn.f32` and `max.f32`; none is accepted by `inspect`. Use `AddRnF32`, `SubRnF32` and `MulRnF32` only for explicit `.rn` operations. Never treat unqualified PTX as separately rounded. Prove normal return for every binding and choice stream. Establish `ideal_outputs_match` on the same physical prefix as the events and numeric observation. Only for `transport_lines` may `lemma_transport_outputs_match` reduce this to decoded equality after `lemma_f32_trace_effects`.
- Keep [conditional grid results](../../../docs/architecture.md#conditional-grid-results) separate from singleton satisfaction. Check conflict freedom and global coverage independently of local permissions. Preserve the vector copy control where stride 32 aliases two stores across CTAs of width 33.
- Keep the private `copy_examples`, `indexed_copy_examples` and `fma_examples` constructions for both SM90a and SM120a. Indexed copy must find sites 3 and 6 for arbitrary candidates at either immediate. Index zero satisfies the singleton contract; index one admits a returning unowned store. For shift, a zero addend must fail the ideal formula and a tighter budget must fail the physical bound at input one, despite identical stored bits.
- `warp::mma_step` models one conditional BF16 collective outside single-thread satisfaction. Supply all 32 live lanes in physical lane order and establish that they participate in the same dynamic instruction. Matching PCs alone do not suffice. Cover every `Next` and never advance on `Unsupported`. It is not a scheduler.
- `tools/ptx-sim` and calibration data are diagnostic evidence about examples, not proof or authorization. Numerical profiles are model assumptions, not proofs about `ptxas` or silicon.
- If a shared-core or public input interface changes, update the affected `templates/kernel/` skill and docs in the same change.

## Checks

```bash
just audit verikernel
just check verikernel
./script/verify exec bash -lc 'cd verikernel && just focus verikernel-spec-model number'
```

`just audit verikernel` runs rule tests and the TCB audit over the five core crates and optional tools, including generated API consistency. `just check verikernel` adds full Verus/Z3 verification with `-V spinoff-all --no-cheating` on the four verified crates, formatting, Clippy and CPU tests. `focus` is a diagnostic shortcut only and cannot replace full verification. Format Verus sources with `verusfmt` and ordinary Rust packages with package-scoped `cargo fmt` (never workspace-wide `cargo fmt` across Verus sources). The full gate includes the optional tools and compiles the standalone runner for both targets without executing it. To run the tools tests separately:

```bash
./script/verify exec bash -lc '
  cargo test --offline --locked -p verikernel-dsl &&
  cargo test --offline --locked -p verikernel-sim --lib &&
  cargo test --offline --locked -p verikernel-sim --test gemm --test attention
'
```
