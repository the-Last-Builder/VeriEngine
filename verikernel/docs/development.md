# Development and CPU checks

These commands apply to the **current checkout**. For migration tasks, read the [approved target](../../docs/verikernel.md) and [acceptance plan](../../docs/verikernel-execution.md) first. The inspection example is a diagnostic fixture, not a production path for external PTX.

Run commands from the repository root; the root recipes and `./script/verify` use the pinned containers rather than host Rust or SMT toolchains.

## Gates and diagnostics

Choose the **smallest sufficient CI tier** for your edit scope rather than running the full 5-root gate on narrow changes:

| Tier | Edit scope / intent | Command | Typical time |
|---|---|---|---|
| **Tier 0** (inner edit loop) | Single Verus lemma/module | `script/verify exec just --justfile verikernel/Justfile focus-fn <pkg> <mod> <fn>` (or `focus <pkg> <mod>`) | `~5s` warm |
| **Tier 0** (inner edit loop) | Fast TCB + ast-grep check (skipping 11-shard mutation suite) | `script/verify exec just --justfile verikernel/Justfile audit-fast` | `~1.5s` |
| **Tier 0** (inner edit loop) | Fast formatting + TCB audit + Clippy across all crates | `script/verify exec just --justfile verikernel/Justfile preflight` | `~4.8s` warm |
| **Tier 1** (single crate / shard) | Format + Clippy + CPU tests for one crate (no `nvcc`, no unrelated crates) | `script/verify exec just --justfile verikernel/Justfile check-pkg <pkg> [test_args...]` | `~3-12s` |
| **Tier 1** (single crate / shard) | One isolated negative-control shard (`1..11`, `shard_N`, or `portable`) | `script/verify exec just --justfile verikernel/Justfile audit-negative-shard <shard>` | `~3-4s` |
| **Tier 1** (single crate / shard) | One verified root under `-V spinoff-all --no-cheating` | `script/verify exec just --justfile verikernel/Justfile verify-pkg <root>` | `~20s-2m` warm |
| **Tier 2** (pre-review / verifier) | Diff-aware minimal affected closure (`fmt` + `audit-fast` + affected `clippy`/`test`/`hw-harness`/`audit-negative`/`verify-pkg`) | `just check affected [base_ref]` (or `script/verify exec just --justfile verikernel/Justfile check-affected [base_ref]`) | `~2s-3m` |
| **Tier 3** (clean-room release gate) | Full 5-root `--no-cheating` Verus + full 11-shard audit + hw-harness + all tests | `just check verikernel` (or `just audit verikernel` for full audit only) | `~6.5m` (`~29s` audit) |

`just audit verikernel` runs the ast-grep rule self-tests, [the TCB audit script](../scripts/audit-tcb.sh), and the 11-shard negative-control suite (`rule-tests/audit-negative.sh` + `portable-rust.sh --assemble`). `just check verikernel` runs fail-fast (`fmt-check` -> `cargo-check` -> `audit` -> clean-room 5-root `verify` with `-V spinoff-all --no-cheating` on `verimath-model`, `verimath-check`, `verikernel-model`, `verikernel-format`, `verikernel-check`). No GPU is required; CPU tests use `ptxas` from the verification container for generated-PTX syntax and spill checks.

Use the recipes, not ad-hoc `cargo verus` commands in a reused build directory. Cargo can report success without rerunning a proof after the selected module or `--no-cheating` flag changes. The release `verify` recipe always starts in an empty temporary target and checks all five roots in dependency order. `verify-pkg`, `focus`, and `focus-fn` keep unmodified dependencies warm in workspace-root `target/verus-verify` or `target/verus-focus` while always running `cargo clean -p <pkg>` on the requested crate so Cargo never skips re-verification across changed Verus arguments. `focus` and `focus-fn` also enforce a default `120s` timeout watchdog (`VERIKERNEL_FOCUS_TIMEOUT`) to catch Z3 `nlsat` stalls fast. Set `--log-dir` outside the temporary build if you need to retain verifier logs.

`focus` and `focus-fn` are diagnostic shortcuts only. Verus does not combine module/function focus with `--no-cheating`, so a focused result cannot replace `verify-pkg` or the full `verify` gate:

```bash
./script/verify exec just --justfile verikernel/Justfile focus verimath-model number
./script/verify exec just --justfile verikernel/Justfile focus-fn verimath-model number lemma_rat_defs
```

## Ordinary Rust consumers

A separate Rust 2024 package can depend by path on `verimath/{model,check}` and `verikernel/{model,format,check}` in this checkout. Cargo fetches the pinned Verus support libraries from crates.io. Use `verikernel_model::{launch::CoreLaunch, KernelProgram}`, `verikernel_format::encode_ptx` and `verikernel_check::bind_ptx` on the CPU. No local Verus installation, Z3, CUDA or GPU is needed. Compiling and running these functions does not prove the program correct or authorize assembly.

The [external consumer test](../scripts/portable-rust.sh) creates a private project and fresh build directory. It exercises positive and negative rounding cases through `verimath_check::numerics::rounding`, checks the exact canonical bytes of an F32 copy, accepts those bytes and rejects an extra trailing byte. It also exercises the public scalar decision, compares work on two live outputs and requires identical checked PTX with or without hints. The [mixed copy](../scripts/consumer/main.rs) uses `Tensor::bf16` and `Tensor::f32` on opposite ports of the same identity function. Use two bytes per BF16 index and four per F32 index. Widening meets zero absolute tolerance; narrowing a bounded input needs a rounding allowance. The audit uses `--assemble`: it also assembles the exact checked F32 and BF16 counted MMA programs on all four targets and both six-panel WGMMA schedules in both storage types on `sm_90a`. A missing program, a mismatched target, local memory use or a register spill fails the check. This requires `ptxas`, not a GPU. The default consumer still needs only Rust:

```bash
# Populate the Cargo cache once if needed.
VERIENGINE_ONLINE=1 ./script/verify exec cargo fetch --locked
VERIENGINE_ONLINE=0 ./script/verify exec bash verikernel/scripts/portable-rust.sh
VERIENGINE_ONLINE=0 ./script/verify exec bash verikernel/scripts/portable-rust.sh --assemble
# Optional CPU measurement, not an acceptance threshold:
VERIENGINE_ONLINE=0 ./script/verify exec bash verikernel/scripts/portable-rust.sh --measure
```

The measurement uses the release build and the same frozen inputs in both orders. It reports the median of 15 batches per path, including hint handling, frame reads, checking and emission, not build, authoring, assembly or GPU time. The live scalar result combines 256 dyadics. The independent 32-element result has a short expression that need not traverse that first derivation for every coordinate. The same comparison runs for the full 16 × 8 × 16 contraction on `sm_90a`. Count `sparse_nodes + dense_nodes + expanded_nodes` on both paths: hint processing is work too. These counters cover reference node visits, not all verification costs.

## Typed PTX from Rust

`./script/verify exec cargo test --offline --locked -p verikernel` runs the typed [scalar](../dsl/tests/scalar.rs), [grid](../dsl/tests/grid.rs) [guard](../dsl/tests/guard.rs) and [loop](../dsl/tests/loops.rs) examples plus the `build` usage and ownership doctests. Use the `verikernel` library, not the CLI binary of the same name. Reading or encoding canonical Rust data does not establish satisfaction.

## Scalar verification

Start from a `Submission` made with `verikernel::build`. Approve the mathematical frame independently. Check the **actual** program and launch for that frame:

```rust
let (s, p, l) = candidate.frames();
let report = verikernel_check::verify(s, p, l, Some(&candidate.hints()));
match report.verdict {
    verikernel_check::Verdict::Pass(kernel) => consume(kernel.frames(), kernel.emit()),
    verikernel_check::Verdict::Fail(witness) => reject(witness),
    verikernel_check::Verdict::Invalid(error) => fix_input(error),
    verikernel_check::Verdict::Inconclusive(reason) => inspect(reason, report.work),
}
```

The [two-output example](../scripts/consumer/main.rs) implements `(x, x + 2^-24)` by FMA, direct addition, subtraction of a negative addend, or a separate multiply and add. Each schedule uses the same specification. The indexed version reuses the input register; hints still refer to the original and updated definitions separately. Omitting the addend violates the ideal result. Reducing only the tolerance to `2^-25` makes the rounded result unacceptable at `x = 1`.

For [indexed functions](opspec-semantics.md#typed-rust-functions), state the seed and mathematical step independently of the register loop. The [external example](../scripts/consumer/main.rs) compares 17 additions of `2^-48` to 17 FMA steps. Reducing only the physical count to 16 violates the ideal formula even with a loose tolerance. An observation uses the same scoped evaluator, not a second interpretation of the step.

The same consumer checks `(x.sum(), (x * weights).sum(), x.prefix_sum())` against two FMA accumulators and a store on every iteration. It declares `[-1, 1]` on both readable inputs with `Tensor::range`, not on the outputs. A zero extent is an invalid tensor, distinct from a zero-trip seeded fold. Changing only the bounds or the tolerance need not change PTX, but requires a new check.

The handlers belong to the caller. `None` instead of `Some(...)` runs without hints. The [ordinary Rust consumer](../scripts/consumer/main.rs) exercises both paths, direct and indexed addressing, reordered stores, reuse of a physical register and independent changes to the implementation and specification. See [what the verdict covers](architecture.md#scalar-verdict). Never authorize a different submission from an enum tag or a digest.

The [causal grouped-query references](../../verimath/api/tests/attention/mod.rs) define softmax over the inclusive prefix with exact real weights. For example, `s384_kv2::freeze()` exposes Q, K, V and the output as contiguous head-major buffers. Four query heads share two KV heads; each adjacent pair of query heads uses one KV head. The two folds read the same weight producer. These are math inputs, not verified attention implementations.

The [two-pass author](../scripts/consumer/causal.rs) uses the same frozen functions for lengths 128 and 384 and for one and two KV heads. Each CTA interleaves the query head into the low two bits of its index. The first sweep finds the masked maximum from a finite `-16` seed. The second recomputes the scores, reads V even for masked keys and uses the same F32 weight in both accumulators. The final store narrows to BF16. The consumer compares runs with and without a suggestion. It changes grouping, V, the diagonal mask, dot length or key coverage without changing the spec or launch.

`--assemble` checks the target and spill diagnostics for the 16 causal candidates. Their **unverified** PTX comes from structural encoding, not a passing verdict. An unsupported exponential can stop preparation before any hint or semantic check of the 72 negative variants. Do not count those stops as refutations.

For a one-dimensional launch use `Launch { entry, target, grid: [2, 1, 1], block: [33, 1, 1] }`. Read `CtaIdX` and `TidX` into register definitions. The consumer checks a 66-element vector using `cta * 33 + tid` on all four tags. Changing only the stride to 32 yields two stores at index 32; changing only the extent to 67 leaves index 66 unwritten. A stride of 34 instead stops at an out-of-range address on thread 65. The successful copy uses zero algebraic tolerance, not a claim that real zero preserves the sign bit of a loaded word.

Use `k.while_lt_u32(iv, limit, step, (words, floats), body)` with a positive step. Pass `([], [])` for no carries. The body receives fresh definitions for the induction variable and the carried values and must return current definitions of the same registers, in order. Read the returned exit definitions, not stale pre-loop handles. In the [consumer](../scripts/consumer/main.rs), a 16-thread tile processes 17 words by guarding both memory operations. A bound of 16 on that guard misses the last word. A bound of 18 instead attempts an unsupported address. For a top-level F32 carry, use `k.hint(exit).represents(op.math().y, [0])` on the value returned by the loop. No extra move is needed. Replay checks the exit after the final iteration, or the initial value after zero trips. Observing a header, body-local result or nested exit still gives `NestedObservation`.

### Full-warp exchange

Use `let peer = k.shfl_bfly_f32(dst, word, delta)?;` for a full 32-lane butterfly with `delta < 32`. The result in lane `i` is the **pre-instruction** word of lane `i ^ delta`. In-place writes are legal. Describe the reference independently: `let i = x.indices(); let lane = i.floor_mod(i.integer_like(32));` gives `x.at(i - lane + (i.integer_like(31) - lane))` for the mirror permutation. A hint such as `k.hint(peer).represents(op.math().partner, [0]);` names an actual result, not a schedule or a synchronization promise.

The [external consumer](../scripts/consumer/main.rs) checks that permutation through a loop and a full row sum through a five-stage FMA butterfly. The specification folds the row in coordinate order. For each target it compares emitted bytes with and without the shortcut, requires actual reuse, and changes the XOR distance, trip parity, numerical allowance and CTA width independently. `2 × 16` and `32 × 33` do not become legal by pooling lanes across CTAs.

### Synchronous blocks

Use `[32, 1, 1]` for one warp and `[64, 1, 1]` for two. In [typed Rust](../dsl/tests/fragments.rs), reserve an aligned region with `let tile = k.shared_b8(512)?;` outside control flow. Use `k.smem_base`, read `LaneId`, and address one 16-byte row per lane with `k.mad_lo_u32(row, lane, 16, base)?`. For independent fragment indexing use `k.shr_u32`, `k.shl_b32`, `k.and_b32` and `k.xor_b32`. The first argument is the destination, not the old value of that register.

`k.cvt_rn_bf16x2_f32(dst, hi, lo)?` packs the high and low F32 operands. `k.stmatrix_x4_b16` writes four packed words per lane. Put `k.bar_sync()?` where **all** warps arrive before reading the rows with `k.ldmatrix_x4_b16`; synchronize readers before allowing another producer to overwrite them. Equal PCs or checking only the producer's iteration count do not establish participation. The checker tracks each warp through release or retirement and checks the [common completed image](architecture.md#synchronous-blocks).

For `k.mma_sync_bf16_m16n8k16(d, a, b, c)?` use four destination registers, four A words, two B words and four F32 accumulators in PTX slot order. Compare all required output coordinates to the formula on the original inputs. Internal BF16 rounding and Tensor Core error still count against that formula. Static construction and emission alone certify neither the result nor hardware conformance.

For a partial tile, never mask an invalid load after the fact. The [public consumer](../scripts/consumer/main.rs) loads the last valid element of each row at K=17 and uses `k.selp_f32(dst, element, zero, active)?` to zero the unused lanes before packing. Both operands must be defined. This preserves a common PC at the next MMA. A lane-divergent loop reaching the MMA is not interchangeable with that proof. At K=32 the same two-input formula covers either order of the two adjacent 16-term segments; the real sum may regroup, but the physical bound follows the actual C chain.

`counted_product` uses that same K=32 specification and launch with one static MMA inside `while_lt_u32`. Start four distinct F32 carries at zero. Advance both operand panels by `16 * 2` bytes for BF16 ports or `16 * 4` bytes for F32 ports, even though accumulation uses F32 in both cases. The K=17 masked tail, reversed K=32 panels and counted product use the same formulas and absolute budgets for either storage type. To suggest four live-outs, bind the fresh moves from the returned carries, not the body definitions. Changing the operand stride to zero repeats the first panel and fails the ideal comparison even with those suggestions.

The [ordinary Rust consumer](../scripts/consumer/main.rs) checks three synchronous examples on all four target tags, with and without suggestions:

- A full 16 × 8 × 16 contraction checks 128 outputs against a mathematical fold. It changes A or B fragment order, output placement and the error allowance independently.
- Two warps exchange a tile and compute `y = x + 16` for `x` in `[-1, 1]` with absolute error at most `2^-10`. Missing publication, one-sided synchronization, missing or aliased rows, corrupted values and early reuse do not pass.
- A single warp alternates two shared slots across seven generations, including a prologue and drain. It checks the accumulated result, not just the final barrier count. Missing release, a lost generation and a stale drain do not pass.

For example, after `let d = k.mma_sync_bf16_m16n8k16(dst, a, b, c)?;`, the four results of lane zero refer to different output coordinates in a row-major tile of width eight:

```rust
for (value, cell) in d.into_iter().zip([0, 1, 64, 65]) {
    k.hint(value).represents(op.math().y, [cell]);
}
```

This names physical definitions, not registers at kernel exit. Reversing the order of the four suggestions does not change the observations. Swapping one coordinate leaves the other three usable; swapping all four restores the ordinary projection path. The comparison checks the complete output and emitted PTX independently of this feedback.

These tests exercise verification and checked emission on the CPU. A matching verdict with suggestions does not establish that any suggestion saved proof work. Inspect `Work` separately.

### Warpgroup publication and reuse

The [ordinary Rust author](../scripts/consumer/warpgroup.rs) uses four full warps in one `sm_90a` CTA. For `m64n8k16`, `k.wgmma_mma_async_ss_bf16` takes two shared descriptors. `k.wgmma_mma_async_rs_bf16` instead takes four packed A words and a B descriptor. `WgmmaAcc::New` starts without a prior accumulator; `WgmmaAcc::InPlace` consumes the live definitions in the same four F32 slots.

After `stmatrix`, publish shared writes with `k.fence_proxy_async_shared_cta()?` and synchronize participants with `k.bar_sync()?`. Order ordinary register writes with `k.wgmma_fence()?` before the async group. After issue, `k.wgmma_commit_group()?` closes the group but does **not** release its destinations. Use `k.wgmma_wait_group(0)?` before ordinary reads. Release readers across the block before reusing a slot.

A controlling branch must agree on each visit across the participants of the instruction it encloses. For an aligned WGMMA fence, `i == (tid.x >> 6)` in a two-trip loop splits 128 threads between trips. Shifting by seven instead puts all four warps on trip zero. For `bar.sync`, include the whole CTA: with 256 threads a shift of seven still splits the CTA, even though each warpgroup agrees internally. A producer-only branch that rejoins before either site need not be uniform across warps.

Use `k.hint(d[0]).represents(op.math().y, [0])` for a top-level destination that denotes that output coordinate in the leader’s lane zero. Check that the suggestion is reused and the emitted bytes match. The [consumer](../scripts/consumer/warpgroup.rs) requires fewer projection visits on the matrix product. An identity copy can reuse a coordinate without reducing the total visit count.

`ring_submission` fills slot zero before the loop. Each iteration issues from one slot while filling the other, then waits and synchronizes before swapping roles. The loop advances by 32 along K; the drain consumes the two final panels. The same six-panel schedule runs with F32 or BF16 global tensors. Only global addressing and conversions change; shared descriptors always refer to BF16 halves. A reused descriptor is not evidence that the new contents have been published. Check the [ordering diagnostics](architecture.md#warpgroup-ordering) at the reached instruction, not just the final bytes.

`RingCase::WaitBeforeB` uses the same `product96` and the same launch. All four warps prepare A for the other slot before `wgmma_wait_group(0)`. Only then does the first warp prepare B. Omitting the reuse wait leaves the checker at `Pending`. The split assembly check additionally rejects `C7520` and requires a zero stack frame. Compare the two schedules separately: the original may assemble with serialization.

### Transfer assembly controls

The [single-warp transfer author](../scripts/consumer/transfer.rs) aligns the tile within its reserved bytes, elects one issuer for a 512-byte copy and waits before reading the BF16 panel. The other two schedules omit the wait or register a different byte count. `--assemble` keeps these 12 **unverified** artifacts separate from the checked products. Do not execute them. Assembling a transfer says nothing about its byte debt, visibility or progress.

## Formatting and generated API

The five verified roots use `verusfmt`; do not run workspace-wide `cargo fmt` over them. The ordinary Rust crates (`verimath`, `verimath-macros`, `verikernel`, `cli`, `tools/ptx-dsl`, `tools/ptx-sim`) use package-scoped `cargo fmt`.

```bash
./script/verify exec bash -lc '
  cd verikernel &&
  find ../verimath/{model,check}/src {model,format,check}/src \
    -name "*.rs" -exec verusfmt --check {} + &&
  cargo fmt -p verimath -p verimath-macros -p verikernel -p verikernel-cli -p verikernel-dsl -p verikernel-sim -- --check
'
```

[PUBLIC_API.rs](../../tools/ptx-dsl/PUBLIC_API.rs) is generated from rustdoc JSON. Regenerate with `just audit sync-api` and verify byte-for-byte with `just audit api`; the DSL generator is [tools/ptx-dsl/gen_dsl_api.py](../../tools/ptx-dsl/gen_dsl_api.py). Do not edit the generated header by hand.

## Inspect command

The public binary is `verikernel` in package `verikernel-cli`. Its only subcommand is `inspect`, which reads four inputs and prints frozen structures without proving or validating kernel behavior:

```bash
./script/verify exec bash -lc '
  cargo run --offline --locked -p verikernel-cli -- inspect \
    --ptx kernels/copy.ptx \
    --math kernels/copy.rs \
    --spec kernels/copy.spec.json \
    --launch kernels/copy.launch.json
'
```

The exact accepted example uses these four files.

`kernels/copy.rs` (parsed by the untrusted `syn` frontend, never executed):

```rust
fn copy(x: &[f64]) -> f64 { x[0] }
```

`kernels/copy.spec.json` (operator manifest; `x` and `y` are rank-one F32 buffers of extent one):

```json
{
  "dims": [],
  "scalars": [],
  "buffers": [
    {"name": "x", "dtype": "f32", "shape": [{"kind": "const", "value": 1}], "access": "in"},
    {"name": "y", "dtype": "f32", "shape": [{"kind": "const", "value": 1}], "access": "out"}
  ],
  "constraints": [],
  "outputs": [{"target": "y", "function": "copy"}],
  "numerics": {
    "mode": "exact_algebraic",
    "min_acc_dtype": "f32",
    "require_finite": true,
    "default_tolerance": {"kind": "bounded", "abs_tol": 0.0, "rel_tol": 0.0, "scale": "exact"}
  }
}
```

`kernels/copy.launch.json` (launch binding for the single-thread inspection subset):

```json
{
  "entry": "copy",
  "target_sm": "sm_90a",
  "block": [1, 1, 1],
  "grid": [1, 1, 1],
  "params": [
    {"name": "src", "buffer": "x"},
    {"name": "dst", "buffer": "y"}
  ]
}
```

`kernels/copy.ptx` (canonical straight-line PTX 8.7 subset; `sm_120a` is also accepted when the launch and `.target` agree):

```ptx
.version 8.7
.target sm_90a
.address_size 64
.visible .entry copy(.param .u64 src, .param .u64 dst)
{
    .reg .b64 %rd<2>;
    .reg .f32 %f<1>;
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst];
    ld.global.f32 %f0, [%rd0];
    st.global.f32 [%rd1], %f0;
    ret;
}
```

`inspect` freezes the math source and manifest into an immutable `OpSpec`, binds `src` to buffer 0 and `dst` to buffer 1 in launch parameter order, and parses the PTX body into a `KernelProgram`; the read-only parser is implemented in [cli/src/inspect.rs](../cli/src/inspect.rs) and [cli/src/ptx.rs](../cli/src/ptx.rs). Inspection requires two F32 buffers with no declared dimensions or scalars, block and grid `[1,1,1]`, target `sm_90a` or `sm_120a`, and a matching PTX 8.7 header, entry and parameter order. The frontend also accepts rank-two `Matrix` examples. The [satisfaction predicate](architecture.md#single-thread-satisfaction-subset), not inspection, requires rank-one buffers in declaration order. Optional register declarations may appear in bank order (`%p`, `%h`, `%r`, `%rd`, `%f`) with nonzero decimal counts; the only instructions are `ld.param.u64`, `ld.global.f32` and `st.global.f32`, followed by one final `ret;`. Unknown fields, duplicate JSON fields, mismatched header parameters, extra instructions, directives or comments are input errors; nothing is dropped or repaired.

On success, stdout starts with `INSPECT ONLY · not verified` and then prints the bound entry/target/block/grid, parameters, parsed program and frozen `OpSpec` projection. The command is read-only, writes no files and exits 0. Input errors go to stderr and exit 2. The command emits no verification verdict.

This is inspection only. It proves no specification obligation, issues no verdict or authorization, invokes no assembler, produces no cubin or attestation and emits no VeriEngine candidate. The frozen `verikernel.opspec.frozen.v1` JSON and parsed program are for author review; neither is a proof wire format.

## Tools and CPU experiments

Use the [current Rust DSL](../../tools/ptx-dsl/README.md) for PTX development. `KernelBuilder::finish_with_hints()` captures optional index, address, guard and loop records automatically. `inspect` does not read the JSON or accept the broader DSL instruction set. The [target typed hints](../../docs/verikernel.md#typed-ptx-and-hints) may be supplied by authors or helpers; do not extend the row-based JSON protocol to implement them.

`tools/ptx-dsl` and `tools/ptx-sim` are outside the core and neither the verified roots nor math authoring depends on them. The full gate includes their tests. To run them separately:

```bash
./script/verify exec bash -lc '
  cargo test --offline --locked -p verikernel-dsl &&
  cargo test --offline --locked -p verikernel-sim --lib &&
  cargo test --offline --locked -p verikernel-sim --test gemm --test attention
'
```

The `tools/ptx-sim` library tests cover PTX syntax rejection of lossy directives, decimal floats, qualifiers and malformed punctuation, integer radices, scoped calls, tensor-map traces, multi-rank views over reusable buffers and numerical codecs. The `gemm` and `attention` integration tests generate Hopper `sm_90a` and Blackwell `sm_120a` kernels with `tools/ptx-dsl`; they include assembly checks with `ptxas` (asserting zero stack frame, spill loads and spill stores) and simulations of concrete launches against independent `f64` magnitude budgets. Negative controls distinguish repeated and skipped K tiles, reversed subtiles, swapped fragments and accumulators, alternate issue orders, missing diagonal masks, skipped K/V tiles and omitted QK slices; for example, omitting the causal diagonal mask changes the first attention output from `0.5` to `0.0078125`, beyond the `0.05` budget. These are CPU experiments, not a proof or an authorization path.

`check-hw-harness` requires a successful `flagship_assembles` test in each suite and builds the standalone [cuBLASLt runner](../../tools/ptx-sim/sota_driver_cublaslt_runner.cu) with `nvcc` for both targets. It never runs the binaries; execution requires a GPU. Neither compilation nor [historical calibration data](../../tools/ptx-sim/calibration/sm120_error_bounds_calibration.json) establishes hardware correctness.
