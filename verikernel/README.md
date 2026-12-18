# VeriKernel

**Implementers:** read the [approved target](../docs/verikernel.md) and [migration and acceptance rules](../docs/verikernel-execution.md) first. This page describes the **current checkout**, not a requirement to preserve its parser, package names or hint format. The target uses VeriMath, Typed PTX only and optional author-written hints. Do not assume the target APIs are available here.

VeriKernel is a Verus/Z3 specification and proof workspace for NVIDIA Hopper and Blackwell PTX. Its declarative crates define operator specifications, target numerical assumptions, PTX execution semantics and structural encoding. The current CLI only parses and prints frozen inputs: it does not verify a kernel, assign a verdict, assemble PTX, create attestations or authorize deployment.

## Crates and tools

| Location | Responsibility |
|---|---|
| [verimath-model](../verimath/model/) | Declarative `OpSpec`, exact numbers, completed reals, storage decoding and nearest-even rounding. |
| [verimath-check](../verimath/check/) | Verified algebra, finite arithmetic, numerical bounds and rounding certificates. |
| [verimath](../verimath/api/) and [verimath-macros](../verimath/macros/) | [Typed Rust math](docs/opspec-semantics.md#typed-rust-functions) with `#[function]`, indexed ports and frozen graph values. Not a checker. |
| [verikernel](dsl/) | [Typed PTX](docs/architecture.md#typed-ptx) over a frozen math interface. Produces canonical inputs and optional observations, not verdicts. |
| [verikernel-model](model/) | Declarative physical launch, target profiles, PTX IR, operational semantics, F32 effects, `kernel_satisfies_spec`, BF16 collective semantics and the canonical encoding relation. |
| [verikernel-format](format/) | Verified canonical codecs for `OpSpec`, `KernelProgram` and `CoreLaunch`, structural lowering and PTX 8.7 byte emission. No verdict. |
| [verikernel-check](check/) | [Public scalar verification](docs/development.md#scalar-verification), checked PTX, violation witnesses and component checks for layout, resources, operands and concurrency. |
| [cli](cli/) | Thin, untrusted input parsing and I/O. `verikernel inspect --ptx --math --spec --launch` freezes Rust math and a manifest into an `OpSpec`, binds a launch, parses a straight-line PTX subset and prints `INSPECT ONLY · not verified`. There is no `ptxas`, cubin, attestation or candidate path. |

Optional tools live under `tools/` and have no core dependents:

- [tools/ptx-dsl](../tools/ptx-dsl/): standalone zero-dependency PTX builder for experiments. `finish_with_hints()` automatically retains optional index, address and control-flow candidates. Both outputs are untrusted and require independent checking. `PUBLIC_API.rs` is generated from rustdoc JSON.
- [tools/ptx-sim](../tools/ptx-sim/): pure-CPU PTX simulator, numerical codecs, historical calibration and CPU experiments. It has no VeriEngine runtime and no verifier dependency; simulation and calibration results are evidence about examples, not proofs or authorization.

## What is formalized

`verikernel_check::verify` checks canonical `S`, `P` and `L` with optional typed observations. For the supported [scalar subset](docs/architecture.md#scalar-verdict), a `Pass` binds the exact inputs to a checked PTX module. The formula may include [finite indexing, recurrences and regular dot products](docs/opspec-semantics.md#typed-rust-functions) within the executable projection limits. It does not establish assembler or hardware behavior. No other component, CLI result or experiment may substitute for a checked kernel.

The following results have separate scopes:

- **[Analytic rounding](docs/architecture.md#analytic-rounding).** Exact rescaling holds for signed arguments. Executable interval checks certify a single F32 code for `1/sqrt(x)` or `1/ln(x)` throughout a closed input range. Failure to certify is inconclusive.

- **Structural encoding.** `verikernel_format::lower_ptx` returns a `VerifiedPtxModule` with resolved, unique labels and a final `ret`. `verikernel_format::encode_ptx` returns canonical PTX 8.7 bytes satisfying `spec_ptx_refines_program`. Both succeed exactly when the program is structurally emittable for the launch. Neither establishes operator correctness, execution safety or permission to assemble.
- **[Counted loops](docs/architecture.md#counted-loop-execution).** For a positive step and non-wrapping final index, the flat unsigned loop takes five control steps per trip plus four to exit, in addition to body steps. Progress through an entered body and preservation of its induction and limit values are separate obligations.
- **Local access search.** [bind_ptx](check/src/access.rs) compares the complete supplied PTX with the canonical encoding. On a match, reuse `BoundPtx::find_access` to look for adjacent address calculations and F32 loads or stores without re-encoding. Optional typed candidates can change which occurrence is found, not whether one exists. Neither operation parses PTX or DSL JSON. A match alone does not prove safety: both the private singleton indexed copy and its returning out-of-bounds variant have the same two sites.
- **Declared-grid satisfaction.** `verikernel_model::satisfaction::kernel_satisfies_spec` requires a valid specification, legal program and launch, and a physical realization for every legal input. For every binding, initial memory and joint choice stream, every thread must return normally. The proof must exclude conflicting accesses, count all required stores exactly once, and satisfy ideal and numerical requirements on one completed image. The [F32 subset](docs/architecture.md#declared-grid-satisfaction) uses static one-dimensional grids and pointer-only, rank-one buffers. The executable checker replays bounded grids with separate inputs and outputs, including guarded tails, counted loops with carried registers, [full-warp butterfly exchange](docs/development.md#full-warp-exchange) and [synchronous CTA execution](docs/development.md#synchronous-blocks) with aligned shared rows, BF16 conversion and MMA. A private symbolic vector proof covers legal launches through 2³² elements; that size is not a replay guarantee.
- **[Conditional grid results](docs/architecture.md#conditional-grid-results).** Ordinary threads, shuffle-only warps and synchronous blocks have distinct scheduling theorems. A block result covers admissible shared placements, numerical requests and eligible service orders. Eventual completion requires service progress. No theorem alone guarantees hardware conformance.

Numerical profiles are explicit model assumptions, not proofs about `ptxas` or silicon. See the architecture and TCB documents for exact scope and residual trust.

## Start here

From the repository root:

```bash
just audit verikernel        # Rule tests, core/tool DAG audit, source rules and generated DSL API check
just check verikernel        # Full formal and CPU gate, no GPU required
```

- [Architecture](docs/architecture.md): crate graph, structural encoding, satisfaction subset and tools.
- [OpSpec semantics](docs/opspec-semantics.md): canonical specification, directed rounding, frontend and counterexamples.
- [TCB and audit](docs/tcb-and-audit.md): human-audited sources, mechanical checks and residual assumptions.
- [Development](docs/development.md): typed scalar verification, hint measurements, `inspect`, formatting and focus diagnostics.
- [Authoring API](../tools/ptx-dsl/PUBLIC_API.rs) and [kernel workflow](.agents/skills/verikernel/SKILL.md).
