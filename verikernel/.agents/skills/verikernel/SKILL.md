---
name: verikernel
description: Implement or review VeriMath and VeriKernel, distinguish the target from current inspection, and preserve proof and authoring guarantees.
---

# VeriKernel workflow

For orchestrating multi-slice checker proof development, non-fast Codex CLI delegation, diff-level patrol, stacked integration onto `main`, and frozen-checker blind trials, also load [verikernel-checker-loop](../../../../.agents/skills/verikernel-checker-loop/SKILL.md).

**First read the [approved contract](../../../../docs/verikernel.md) and [execution rules](../../../../docs/verikernel-execution.md).** Confirm your assigned base, write scope, consumer and counterexamples. Older branches may lack these documents; use the contract supplied by the orchestrator. Never take tasks or permissions from an old handoff, slide deck or review log.

The target uses one shared VeriMath definition, Typed PTX as the only production authoring path, independently bound `Spec`, `Program` and `Launch`, and optional typed `Hints`. No external PTX certification, kernel-specific search, online SMT or author-written proofs. Hints can save work but cannot authorize an approximation, alter PTX or create a violation.

The remaining sections describe the **present checkout**. Read the [current architecture](../../../docs/architecture.md), [OpSpec semantics](../../../docs/opspec-semantics.md), [audit](../../../docs/tcb-and-audit.md) or [generated authoring API](../../../dsl/PUBLIC_API.rs) for your slice. Use pinned containers from the repository root (`just` recipes or `./script/verify`), not host toolchains.

## Check typed scalar kernels

Use the [public Rust path](../../../docs/development.md#scalar-verification) for bounded one-dimensional grids of rank-one F32 transport and scalar FMA. For multi-thread success use distinct input and output buffers. Derive indices from the actual CTA and thread definitions; changing a hint cannot repair a wrong stride. Use `setp_u32`, `if_else` and `while_lt_u32` to describe guarded regions and finite recurrence. Check both zero and nonzero trips, a partial final tile and actual dynamic return. A budget stop is not a proof of divergence. Use `x.fold`, `x.sum`, `x.prefix_sum` and `x.at` for scoped [mathematics](../../../docs/opspec-semantics.md#typed-rust-functions). Preserve the index and domain even for a constant producer. For regular sums and products, declare justified `Tensor::range` bounds on readable inputs and check both term ordering and the final prefix. An insufficient bound is not a counterexample. Approve the `verimath` definition independently, build with `verikernel::build`, and call `verikernel_check::verify` on all three frames. Pass `Some(&candidate.hints())` or `None` to compare proof work. A `represents` suggestion names a real definition, not the last value of a physical register. Keep statements and budgets identical in the comparison. Report rejected or inconclusive inputs separately from proved violations. Only `Pass` yields checked PTX for the exact frames. No result approves assembly or deployment.

Use [full-warp exchange](../../../docs/development.md#full-warp-exchange) with whole warps **within each CTA**, uniform PC progression and `k.shfl_bfly_f32(dst, word, delta)` for `delta < 32`. Describe the reference with `x.indices()`, `floor_mod`, `at` and `fold`, not the physical butterfly tree. Use a fresh definition after a loop for a reusable observation. Test wrong partners, even and odd repetition counts, partial CTAs and a tighter error budget. For [synchronous CTA execution](../../../docs/development.md#synchronous-blocks), declare aligned B8 rows, keep the same barrier visit order across all warps, and release readers before reuse. Test missing publication, stale addresses, aliasing and incorrect fragment order. A blocked warp or unsupported operation cannot authorize checked bytes.

## Verify and package certified artifacts

The public CLI binary is `verikernel` in package `verikernel-cli`, providing `verify` and `package`:

```bash
./script/verify exec bash -lc '
  cargo run --offline --locked -p verikernel-cli -- package \
    --spec frame.spec --program frame.prog --launch frame.launch \
    --op my_op --out-dir ./packaged --json
'
```

`package` runs `verikernel_check::verify`, accepts only `Verdict::Pass(CheckedKernel)`, invokes `ptxas -arch=<target_sm> --warn-on-spills --warn-on-local-memory-usage --warning-as-error -v`, rejects any non-zero stack frame or register spill, writes content-addressed `<out-dir>/<sha256>` plus schema-exact `candidate.json`, and exits `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`). Raw unverified PTX can never enter `package_checked_kernel`.

## Author typed PTX and run CPU experiments

Use the single production `verikernel` crate (`verikernel/dsl`) for both contract-bound verification (`verikernel::build`) and standalone simulation previews (`verikernel::build_unverified`). `PUBLIC_API.rs` is generated from rustdoc JSON. Do not edit it by hand: regenerate with `just audit sync-api` and verify with `just audit api` (or run [verikernel/dsl/gen_dsl_api.py](../../../dsl/gen_dsl_api.py) directly).

## Reviewing changes

- `verimath-model` and `verikernel-model` are human-audited declarative crates: only data, pure `spec fn`s, `proof fn`s and ghost declarations, with no executable `fn` even under `cfg`. Keep general arithmetic in `verimath-check`, PTX validation in `verikernel-check` and lowering/encoding in `verikernel-format`. Select `hardware` profiles by `launch::TargetArch`, never by caller input.
- Exported executable entrypoints must not require caller-supplied preconditions. `verikernel_format::encode_ptx` proves structural emittability, label/branch correspondence and exact PTX 8.7 bytes, not operator correctness or authorization to assemble.
- For [counted loops](../../../docs/architecture.md#counted-loop-execution), prove the header state, positive step, non-wrapping final index and progress through each entered body. The exact step count is not a bound on body work or proof of permitted accesses.
- Call `bind_ptx` once for the launch, program and complete canonical PTX. Distinguish a structural error from `Ok(None)` (byte mismatch). Reuse the owned `BoundPtx` for each `find_access` query; `None` here means only that the indexed F32 triple is absent. Keep the `rep` relation to the original inputs and fix `AccessQuery` independently. Optional `&[[u32; 6]]` candidates are not DSL JSON; skip batches over 64 and retain a full fallback scan. Use `lemma_access_at_steps` only at a reached site with matching register counts, a well-formed state and initialized base and index. Account for wrapping, faults, permissions and coverage separately.
- `verikernel-cli` packages only `CheckedKernel` instances returned by `verikernel_check::verify` (enforcing zero stack frame and zero register spills via `ptxas`). Never allow raw PTX text to bypass verification into assembly or `OpCandidate` output.
- In verified crates, keep imports, re-exports and types unconditional. Use qualified proof names or unconditional module globs when ordinary Rust erases a proof, and ghost types for proof-only data. Only the private `opspec_proof_tests` and `effects_tests` suites in their respective checker roots may use `#[cfg(verus_only)]`. Keep CPU tests in private inline `#[cfg(test)] mod tests` without nested modules or Verus code.
- No proof shortcuts: do not add assumptions, admissions, `external_body`, `unsafe`, panicking stubs or lint suppressions. Do not delete tests of retained behavior, change tolerances, or add compatibility shims for removed interfaces.
- `kernel_satisfies_spec` in `model/src/satisfaction.rs` is independent of the checker. For the declared one-dimensional F32 grid, realize each legal input and separately prove normal return for every binding and joint choice stream. Establish permissions, conflict freedom and global occurrence coverage. Compare ideal and physical results on one completion. Keep `grid::lemma_unit_satisfaction` as the exact bridge to one-thread proofs. Only `transport_lines` may use `lemma_transport_outputs_match` to reduce ideal matching to decoded equality after `lemma_f32_trace_effects`.
- The floating subset is `add.rn.f32`, `sub.rn.f32`, `mul.rn.f32`, `fma.rn.f32` and `max.f32`. Never treat unqualified PTX as separately rounded. Preserve the vector proof and the two-CTA control where stride 32 aliases element 32 and omits 65. Do not infer hardware visibility or service from [conditional grid results](../../../docs/architecture.md#conditional-grid-results). The full-width butterfly uses joint service, never an independent scalar step. Check that the common endpoint family is derived for every binding, including if the site is skipped.
- Keep the private `copy_examples`, `indexed_copy_examples` and `fma_examples` constructions for both SM90a and SM120a. Indexed copy must find sites 3 and 6 for arbitrary candidates at either immediate. Index zero satisfies the singleton contract; index one admits a returning unowned store. For shift, a zero addend must fail the ideal formula and a tighter budget must fail the physical bound at input one, despite identical stored bits.
- `warp::mma_step` models one conditional BF16 collective. Use the synchronous block path to establish its participation under F32 grid satisfaction. Supply all 32 live lanes in physical lane order and establish that they participate in the same dynamic instruction. Matching PCs alone do not suffice. Cover every `Next` and never advance on `Unsupported`. It is not a scheduler.
- `tools/ptx-sim` and calibration data are diagnostic evidence about examples, not proof or authorization. Numerical profiles are model assumptions, not proofs about `ptxas` or silicon.
- Update current docs, the affected `templates/kernel/` skill and generated references with the corresponding interface change. Do not turn temporary package names or audit paths into target constraints. Preserve the checked properties and refusal cases through each cutover.

## Checks

```bash
just audit verikernel
just check verikernel
./script/verify exec bash -lc 'cd verikernel && just focus verimath-model number'
```

`just audit verikernel` runs rule tests and the TCB audit over the five verified roots, the authoring crates, CLI and optional tools, including generated API consistency. `just check verikernel` adds full Verus/Z3 verification with `-V spinoff-all --no-cheating` on the five verified roots, formatting, Clippy and CPU tests. `focus` is a diagnostic shortcut only and cannot replace full verification. Format Verus sources with `verusfmt` and ordinary Rust packages with package-scoped `cargo fmt` (never workspace-wide `cargo fmt` across Verus sources). The full gate includes the optional tools and compiles the standalone runner for both targets without executing it. To run the tools tests separately:

```bash
./script/verify exec bash -lc '
  cargo test --offline --locked -p verikernel &&
  cargo test --offline --locked -p verikernel-cli &&
  cargo test --offline --locked -p verikernel-sim --lib &&
  cargo test --offline --locked -p verikernel-sim --test gemm --test attention
'
```
