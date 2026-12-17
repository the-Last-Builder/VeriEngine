# VeriKernel

VeriKernel is a proof-carrying code (PCC) compiler for NVIDIA Hopper and Blackwell. It checks a kernel against an operator specification and a launch binding, then emits canonical PTX. **Only the checked emitter's bytes go to `ptxas`.** A supplied PTX file inherits that guarantee only if its bytes match the emission exactly.

The nine crates separate what reviewers must read from what the checker must prove:

| Tier | Crates | Responsibility |
|---|---|---|
| 0 | [spec_model](spec_model/), [hardware_numerics](hardware_numerics/), [ptx_semantics](ptx_semantics/) | Human-audited contracts, GPU profiles, semantics and target theorems |
| 0.5 | [spec_io](spec_io/) | Audited operator and launch JSON decoding, validation, directed rounding and lowering |
| 1 | [certified](certified/) | Verus-verified witness checking and PTX emission |
| 2 | [dsl](dsl/), [synth](synth/) | Dependency-free authoring; untrusted VKIR and proof decoding, PTX parsing and witness generation |
| 2 | [sim](sim/) | CPU simulation, reference evaluation and tests only; no crate depends on it |
| 3 | [cli](cli/) | Verification, assembly, optional in-toto attestation and veriengine integration |

The CLI uses `spec_io` and `synth` directly, never `sim`. All certificate checking runs inside Verus-verified `verikernel-certified` on the CPU without an online solver (Verus uses Z3 ahead of time to verify the checker itself). VeriKernel supports two explicitly labeled verification modes:

- **`certified_ir`**: canonical VKIR and flagship PTX (`elementwise`, BF16 GEMM, causal GQA FlashAttention) checked for Theorem 1 (contract + numerics) and Theorem 2 (byte-exact canonical PTX emission).
- **`certified_general`**: general production PTX kernels checked by Verus-verified certificate checkers for N-D memory/sync/loop safety (`general/`), CFG/loop extended-real numerics (`general_num`), and algebraic/specialized functional equivalence (`algebra/`, `func_dag`, including TopK networks, paged attention, chunked WY recurrence, and grouped MMA tiles).

## Start here

From the repository root:

```bash
just check verikernel        # Full formal and CPU gate, no GPU required
just audit verikernel        # Dependency, source and public API checks only
```

- [Architecture](docs/architecture.md): how `--ir` and `--ptx` reach the same checker and what its two theorems mean.
- [TCB and audit](docs/tcb-and-audit.md): source inventory, serialization boundary and residual assumptions.
- [Development](docs/development.md): CLI examples, proof iteration, formatting and flagship benchmarks.
- [Authoring API](dsl/PUBLIC_API.rs) and [kernel workflow](.agents/skills/verikernel/SKILL.md).
