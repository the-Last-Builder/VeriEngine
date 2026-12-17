---
name: verikernel
description: Author, check and compile proof-carrying Hopper and Blackwell kernels from VKIR or PTX, and review the VeriKernel trust boundary.
---

# VeriKernel kernel workflow

Read the [architecture](../../../docs/architecture.md) before changing a proof or the [authoring API](../../../dsl/PUBLIC_API.rs) before writing a kernel. Use `script/verify` from the repository root.

## Author and check

- Keep the independent `OpSpec` fixed. Match the entry name, argument order and widths, target SM, block and grid, shared memory and tensor maps in `LaunchBinding`. Do not relax ranges or tolerances to obtain a pass.
- Use `KernelBuilder::finish_vkir_json` for structured input or supply PTX that can be lifted into the supported subset. Compute logical warp IDs from thread IDs, not volatile physical warp slots. Check TMA layout, barrier participants and accumulator lifetimes against the target profile.
- Pass exactly one of `--ir` and `--ptx` to either command. Use your own input paths:

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- verify \
  --ir kernel.vkir.json --spec spec.json --launch launch.json
./script/verify exec cargo run --offline --locked -p verikernel-cli -- compile \
  --ptx kernel.ptx --spec spec.json --launch launch.json \
  --out-cubin kernel.cubin --out-attestation statement.json
```

`compile` rechecks the program. It sends the **emitted canonical bytes** to `ptxas`. Attribute a result to supplied PTX only on exact byte identity. `--out-attestation` requests an optional in-toto statement, not a proof or signature. Do not assemble an unchecked replacement file.

## Diagnose a rejection

Inspect the reported site and compare the instruction, register and buffer bindings with the witness. For GEMM or attention, check tile coverage, warp roles, ring reuse and producer/consumer synchronization before changing arithmetic. For numerical failures, check the input envelope, casts and attention denominator. CPU simulation can reproduce examples, not certify a fix. Do not ship a failed or inconclusive candidate.

## Changes to the compiler

- `spec_model`, `hardware_numerics` and `ptx_semantics` define the human-reviewed claims. `certified` proves the checker and emitter against them. Keep hardware profiles selected by target, never by witness.
- `dsl` stays dependency-free. `sim` evaluates examples; `synth` converts inputs and proposes witnesses; `cli` owns assembly and artifact I/O. Review the [serialization boundary](../../../docs/tcb-and-audit.md) and [Lesson 60](../../../../lessons.md#60-json-rounding-of-bounds) when converting JSON bounds.
- Iterate with `./script/verify exec bash -lc 'cd verikernel && just focus verikernel-spec-model number'`. Finish with `just check verikernel` for full Z3 verification, audit, formatting, harness builds, lint and CPU tests. Follow the [development guide](../../../docs/development.md) for live runs on allocated hardware.
