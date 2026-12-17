# Development and hardware checks

## Verification loop

Run these commands from the repository root. The root recipes use the pinned `script/verify` container; do not substitute a host Rust or SMT toolchain.

```bash
just check verikernel
just audit verikernel
./script/verify exec bash -lc 'cd verikernel && just focus verikernel-spec-model number'
./script/verify exec bash -lc 'cd verikernel && just verify'
```

`focus` checks one module for quick feedback. Verus does not allow `--no-cheating` with module selection, so a focused result cannot replace `verify`. The latter verifies all four Verus crates with Z3 only. The full `check` recipe adds the [audit](tcb-and-audit.md), formatting, harness builds, strict Clippy and CPU tests for all nine crates.

Use `./script/verify exec bash -lc 'cd verikernel && just fmt'` to format, or `just fmt-check` in the same container directory to check. The recipes use `verusfmt` for `spec_model`, `hardware_numerics`, `ptx_semantics` and `certified`, and package-scoped `cargo fmt` for `spec_io`, `synth`, `dsl`, `sim` and `cli`. Never run workspace-wide `cargo fmt` on Verus sources.

For operator and launch JSON changes, run `cargo test --offline -p verikernel-spec-io` inside the verification container. This exercises the audited boundary without linking the PTX parser, checker or simulator. Keep parsing and lifting tests in `synth` and simulator comparisons in `sim`. The simulator has no dependents: run its tests explicitly, since testing `cli` or `synth` alone cannot exercise it.

```bash
./script/verify exec bash -lc 'cargo test --offline -p verikernel-sim --test certified_gemm --test certified_attention'
```

## Verify and compile

Prepare an independent `spec.json` and the matching `launch.json`. Select **one** input per command: `--ir` for VKIR from the [builder](../dsl/PUBLIC_API.rs), or `--ptx` for a supported external PTX file. For example, with inputs in your repository's `kernels/` directory:

```bash
./script/verify exec bash -lc '
  cargo run --offline --locked -p verikernel-cli -- verify \
    --ir kernels/kernel.vkir.json --spec kernels/spec.json --launch kernels/launch.json
'
./script/verify exec bash -lc '
  cargo run --offline --locked -p verikernel-cli -- compile \
    --ptx kernels/kernel.ptx --spec kernels/spec.json --launch kernels/launch.json \
    --out-cubin kernels/kernel.cubin --out-attestation kernels/statement.json
'
```

Both commands check the witness. `compile` can also take `--ir kernels/kernel.vkir.json` instead of `--ptx`. It assembles the checked emission, not the input file. Inspect byte attribution before making claims about the original PTX. Omit `--out-attestation` when no in-toto provenance is needed. If checking fails or is inconclusive, fix the program, binding or witness rather than widening the contract.

## Flagship benchmarks

The [SOTA harness](../scripts/sota_flagship_bench.py) builds BF16 tiled GEMM and causal GQA FlashAttention for each architecture. Check assembly, registers, shared memory, spills and runner compilation without a GPU:

```bash
./script/verify exec bash -lc 'cd verikernel && just check-hw-harness'
```

For a live measurement, first reserve the matching GPU through the lab scheduler. Use an environment with PyTorch, CUDA and cuBLASLt. Set `GPU_ID` to the allocated index and choose `sm_90a` for Hopper WGMMA or `sm_120a` for Blackwell MMA:

```bash
./script/verify gpu "$GPU_ID" python3 verikernel/scripts/sota_flagship_bench.py \
  --arch sm_120a --out target/flagship-sm120a.json
```

The harness compares GEMM with autotuned cuBLASLt and attention with PyTorch SDPA, also timing FlashInfer if available. Review numerical parity and the baseline-to-kernel median time ratio (target at least `0.95`). These are measurements on the selected device, not substitutes for certification.
