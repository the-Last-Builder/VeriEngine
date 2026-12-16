# VeriGraph model verification

A model author defines `(outputs, next state) = F(inputs, weights, current state)`
in an [OpSpec](spec-and-semantics.md). The optimizer supplies a completed
`StepGraph` and the evidence for its kernels. A verifier can check these files
without a partition request, graph rewrite log or trusted optimizer.

## Run a check

Use the [replay examples](../README.md#verify-a-final-stepgraph) or supply your own files.

```bash
./script/verify exec target/debug/verikernel verify \
  --spec model.json --graph final.json --program forward --evidence modules.json --json
```

Omit `--program` if the graph has exactly one Step program. The default check
covers one execution. Add [`--inductive`](#repeated-calls) to require the
contract on repeated calls. The graph path is relative to the working
directory. Relative module sources resolve beside the graph. For a deployed
`add.cubin`, the default evidence files are `add.ptx`, `add.spec.json` and
`add.launch.json` in the same directory.

Use `--evidence` to redirect some or all of these lookups. Each key is a module
name in the graph. Relative evidence paths resolve beside the manifest.

```json
{
  "residual_add": {
    "ptx": "kernels/add.ptx",
    "spec": "specs/add.json",
    "launch": "bindings/add.json"
  }
}
```

The model is a separate input. Keep it under the author's control. To import an
existing set of approved functions and bindings, use
[`fuse-spec`](spec-and-semantics.md)
with an author-owned request such as [the two residual calls](../../templates/kernel/partition/residual_pair.json).
Explicitly choose which casts are part of the model. Deriving the reference
bindings from the optimized graph would make a swapped input invisible.

## What is checked

1. **Program and domain.** Makos validates the graph. Model names identify external
   inputs, weights, outputs, state and dimensions. Compare access, dtype and
   symbolic extent after substitution. A model can constrain a dimension by
   `min`, `max`, `eq` and `multiple_of`. Split the admissible domain at every
   inclusive `when` endpoint and form the Cartesian product. Every launch guard
   is constant in each resulting region. Makos still requires a statically valid
   program over its own domain. Only guards on constants and direct variables are
   supported. More than 4096 joint regions gives `INCONCLUSIVE`.
2. **Deployed code.** For every reachable module, compare the actual cubin SHA-256
   with the graph. Recheck PTX, kernel spec and launch binding under the contract,
   memory, synchronization, functional and numerical domains with Z3 and CVC5.
   Reassemble that PTX with the pinned `ptxas` and compare the result with the
   cubin. Check the sibling `.cubin.vkcert.json` against the rebuilt certificate
   when present. A manifest cannot redirect the deployed cubin. Hashes identify
   the checked bytes. They provide no signature or protection against subsequent
   replacement.
3. **Invocation.** Resolve actual argument positions through the verified PTX ABI
   and Makos call bindings, including op-local buffers and reused workspaces.
   Check the entry, launch geometry, shared memory, access and scalar bindings.
   Reconstruction uses the selected launches in program order. Scheduling and
   storage safety depend on the Makos verifier.
4. **Model function.** Compose the bound stages using the existing fusion rules.
   Check operand coordinates before erasing a boundary. Intern definitions by
   operation, attributes, output port and operand identities. Compare each
   observable by name, including state writes. This admits independent
   reordering, renaming, recomputation and sharing. For algebraic models the
   existing bounded polynomial checker also recognizes addition and
   multiplication in a common coordinate domain. Unsupported equivalences can
   remain open. With a single matching ABI the verifier can check PTX against
   the model directly, including algorithm-specific properties such as an
   attention window.
5. **Precision.** Propagate hardware intervals and error envelopes through
   actual stores and subsequent loads. An intermediate range required by a
   consumer must follow from the producer. Each final tolerance applies to the
   author's function. See the numerical contract below.

`verikernel::graph::check_model_math` returns a `CheckedModel` for the validated
composition. It assumes the supplied stage bindings are correct.
`verikernel::verify::check_graph_numerics` takes that composition and the ordered
PTX and launch pairs. The CLI performs the separate ABI, artifact and per-kernel
checks required for a complete result. VeriGraph uses ordinary Rust. Verus
verification of the VeriKernel core does not extend to the graph adapter, the
Rust composition rules, Makos, the assembler or GPU hardware.

## Numerical contract

Use `exact_algebraic` for an ideal function. Author-specified conversions
remain part of that function. A candidate may use a matching storage conversion
on a private edge. The verifier first tries to preserve all casts, then tries
the fusion engine's mathematical storage policy. A reduced-precision store
still contributes error to every consumer. Cross-launch bitwise equality is
outside the current proof rules.

Give each bounded input a finite `value_range` and set a default
`numerics.tolerance` or per-output `tolerance`. The latter overrides the
default. The required inequality is

```text
|stored - ideal| <= abs_tol + rel_tol * scale
```

The default scale is `|ideal|`. The magnitude scale uses the cancellation-free
magnitude defined by the kernel contract. For multi-launch paths the checker
uses the stronger exact-scale test until it can justify substitution through
the entire magnitude expression. Certification uses dyadic bounds. JSON
numbers are outward-rounded displays. A bound exceeding the budget can leave
the proof open even when all simulated samples are close.

With no budget the report has `budget_outputs: []` and a null
`budget_verdict`. The algebraic result alone gives no maximum hardware error.
Inspect `contract.finite_policy` as well. With `require_finite` and explicit
numerical bounds, `strict` requires an overflow check. With no explicit bounds,
`conditional_on_no_overflow` retains VeriKernel's assumption that wide inputs
without a range cause no overflow. Intrinsic nonfinite hazards are still checked.
`not_required` means the model did not request finite outputs. Set the input
ranges and output tolerances for a quantitative guarantee. The parser rejects
unknown fields in the model and kernel specs and round-trips binary64 values.
An older JSON parser could decode a decimal one binary64 step away. When
that changes a spec digest, recheck the contract before replacing a certificate.
Existing silicon measurements retain the exact reference used during collection.

## Replay one concrete input

Add `--sample inputs.json` to request a separate check using the PTX simulator.
For example, the following command reproduces a budget violation in an online
attention graph with a BF16 residual sum feeding V.

```bash
./script/verify exec target/debug/verikernel verify \
  --spec target/verigraph-review/attention/value_sum.spec.json \
  --graph target/verigraph-review/attention/value_sum.json \
  --sample target/verigraph-review/attention/sample.json --json
```

A sample is a JSON object with `dims` and `buffers`. Supply the dynamic dimension
values and a flat row-major numeric array for each input, weight and initial
state. Fixed dimensions can be omitted. The checker derives scalar arguments
from those dimensions. It encodes the values once in the declared storage
types, including input rounding, and checks the resulting values against the
model domain. Integer values must be exactly representable. The numeric-array
interface excludes U64 and packed E2M1 inputs.

The simulator follows the selected region's actual kernel arguments. The
reference evaluator computes the model independently in f64. Each output
records the flat index with the largest excess over its allowed error. An
output without a budget records its largest absolute difference and a null
`allowed_error`. The report includes the sample SHA-256 and selected region.

With two zero scores in the second row, the attention result is the mean
of two values. The exact sums are `2.0078125` and `-1.9921875`. The first
rounds to 2 in BF16. At element 32 the model gives `1/128` and simulation
gives `1/256`. The absolute difference `0.00390625` exceeds the allowed
`0.0020390625`. The optional sample check fails with exit 1. The static
bound alone leaves the case's budget verdict `INCONCLUSIVE` with exit 2
when the sample is omitted.

A sample pass cannot settle a universal claim. A sample failure concerns
the simulation and the f64 oracle. Near a tolerance boundary, review the
reference precision and simulator model before drawing conclusions about
real arithmetic or hardware.

## State and scope

An `in_out` tensor is a named input and an observable next state. Logical
`Io(InOut)` and statically sized `Carry` buffers can represent the tensor.
A causal convolution's implicit history update is checked as a guarded
scatter. The proof includes which elements must change, their values, the
order of loads and writes, and preservation of inactive slots. For an
indexed update the author must supply the appropriate index assumptions.
The report includes effective uniqueness constraints, including the default
`unique_except` for the null slot of a causal convolution.

`next_input_range_certified` reports whether the stored post-step range lies
inside the input range. An open range can coexist with a single-step pass.
`zero_error_certified` separately checks the error against the ideal next
state. It uses the dyadic bound before conversion to a displayed float.

The supported path uses full, zero-offset tensors and standalone PTX kernels
for one SM target. Graph error propagation supports FP32, FP16 and BF16
stores and unchanged integer index inputs. Raw state pools, byte slices, peer
accesses, multi-GPU execution, PDL, tensor maps, library calls and general
scalar programs require additional contracts. The checker does not attest
weight file contents, runtime inputs, scheduling performance or silicon
parity.

### Repeated calls

```bash
./script/verify exec target/debug/verikernel verify \
  --spec target/verigraph-review/recurrence/smaller.json \
  --graph target/verigraph-review/recurrence/step.json --inductive --json
```

The model still describes one Step. Induction extends its guarantees to
each call in a finite sequence of arbitrary length. The initial state must
be identical and admissible. Each execution passes its own updated state
unchanged to the next call, preserving state shapes. All other inputs,
including weights, dimensions and slot indices, must satisfy the contract
on each call. Token counts and dispatch regions can change. There is no
claim about an external state pool or the accumulated sum of output errors.

For stateful models this check requires strict finite bounds and algebraic
semantics. It first requires the single-step checks. It then uses one
relation across **all** states and reachable regions.

- **Exact state.** When the stored state has zero error in every region
  and stays inside its required range, the next call satisfies the original
  one-step hypotheses. Exactness concerns mathematical values. It makes
  no additional bitwise claim.
- **Bounded error.** Otherwise, let `E` for each state be its absolute
  tolerance, or zero when absent. Both the stored and ideal inputs must
  lie in the declared interval, with `|stored - ideal| <= E`. This holds
  initially. The checker replays every launch from these input bounds.
  It checks **all** output budgets, containment of both updated states in
  the interval and preservation of each `E`. These facts establish the
  same hypotheses for the next call. The relative component of a budget
  still applies to outputs. It never increases the assumed input radius.

An unproved transition gives exit 2. The one-step verdict is preserved.
The checker does not search for a tighter invariant. A requested sample
still exercises just the initial call.

For `y = s + s` and `s_next = s * s`, all three contracts below use the
same FP32 kernel and a state error radius of `1e-6`. The table gives
outward-rounded upper bounds. The first two columns define the contract.

| State interval | Absolute budget for `y` | State error after propagation | Error in `y` after propagation | Induction |
|---|---:|---:|---:|---|
| `[-0.5, 0.5]` | `3e-6` | `1.015e-6` | `2.060e-6` | Open on state |
| `[-0.4, 0.4]` | `3e-6` | `1e-6` | `2.048e-6` | Pass |
| `[-0.4, 0.4]` | `1e-6` | `1e-6` | `2.048e-6` | Open on `y` |

## Read a report

| Field | Meaning |
|---|---|
| `model_sha256`, `graph_sha256` | Digest of the parsed model serialized canonically, and Makos digest of the verified graph |
| `program`, `contract` | Selected Step, effective input assumptions, numerical policy and state updates |
| `modules` | Per-module digests, kernel verdicts by domain, assembly and optional certificate checks |
| `cases[].bounds` | Inclusive region endpoints subject to the original divisibility constraints |
| `cases[].launches` | Actual call IDs, launch indices, module names and parameter bindings |
| `cases[].outputs[name]` | Per-output math verdict, contributing zero-based `launches`, `expected_inputs` and `actual_inputs` from the two expressions |
| `sample` | Optional PTX simulation compared with the f64 reference, including its own budget verdict |
| `cases[].math_verdict`, `cast_elision`, `direct_ptx_check` | Function check and proof route |
| `cases[].budget_verdict`, `error_bounds`, `state_ranges` | Quantitative proof and one-step state ranges |
| `state_induction` | Requested repetition check, one-step verdict, common relation and assumptions |
| `cases[].state_transition` | Bounds and open obligations when carrying the permitted state error into the next call |
| `failures` | Diagnostics with the affected module, region or observable and available solver witnesses |

A null verdict means the check was not run. Inspect `budget_outputs` to
distinguish no requested budget from missing evidence. A checked region
retains its result when another region lacks kernel evidence. Likewise,
a wrong residual sum can fail for `z` while the normalized `y` still passes.
The input sets describe dataflow and can include operands shared by several
outputs of one primitive.

For example, compare the two `branch` reports below with `bounded.json`.
The model digest and all three module records match. At launch index 2
the last addition receives a different second argument.

| Report | Binding of `y` at launch 2 | Launches contributing to `z` | Inputs of `z` |
|---|---|---|---|
| `independent.bounded.report.json` | `y` | 0, 1, 2 | `r, w, x` |
| `wrong_sum.bounded.report.json` | `workspace_5` | 0, 2 | `r, x` |

Launch 1 still computes the correct observable `y`. The final addition
reads the residual twice, removing the path from weight `w` to `z`.

| Verdict | Exit | Interpretation |
|---|---:|---|
| `PASS` | 0 | All requested checks succeeded within the reported scope. |
| `FAIL` | 1 | A required contract, binding, kernel, artifact, input or requested sample check failed. |
| `INCONCLUSIVE` | 2 | Evidence is missing or a required claim remains unproved. |

## Reproduce the acceptance cases

After [building the examples](../README.md#verify-a-final-stepgraph), use files
from one directory at a time. Each graph uses module paths relative to its own
directory. The saved `*.report.json` files provide the expected results.
Include `--sample` with that directory's `sample.json` to reproduce reports
that contain a `sample` object. Add `--inductive` for `*.inductive.report.json`.

| Directory | Model | Graph | Expected |
|---|---|---|---|
| `pair` | `model.json` | `original.json`, `reordered.json` | Both pass with the same named dependencies |
| `pair` | `model.json` | `swapped.json`, `swapped_reordered.json` | Both fail on the residual dependencies of `y0` and `y1` |
| `branch` | `bounded.json` | `independent.json`, `two_calls.json`, `fused.json`, `recut.json`, `shared.json` | Both output budgets pass in all five graphs |
| `branch` | `bounded.json` | `dispatch.json` | One row passes. The other region retains an open budget even when its sample passes |
| `branch` | `bounded.json` | `bf16.json` | Math passes, `y` is certified and the bound for `z` is insufficient |
| `branch` | `model.json` | The five FP32 versions and `bf16.json` | Algebraic pass without a quantitative claim |
| `branch` | `model.json`, `bounded.json` | `wrong_sum.json` | The normalized output passes. The sum fails on a missing input |
| `contraction` | `model.json` | `step.json` | A BF16 sum feeds a tiled matrix product. Both the proof and sample meet the budget |
| `attention` | `model.json`, `wide.json` | `step.json` | The online implementation passes the intended window and fails the wider one |
| `attention` | `query_sum.spec.json` | `query_sum.json` | Static budget open. The optional sample passes |
| `attention` | `value_sum.spec.json` | `value_sum.json` | Static budget open. The optional sample fails |
| `state` | `reference.json` | `program.json`, `swapped.json` | Correct history updates pass and swapped slot bindings fail |
| `state` | `bounded.json`, `wider.json` | `program.json` | Both pass for one step. Only the first establishes range closure and passes induction |
| `state` | `bounded.json` | `dispatch.json` | The exact state relation holds in both token-count regions |
| `state` | `fixed.json` | `carry.json`, `wrong_capacity.json` | Four slots pass and five slots fail |
| `recurrence` | `model.json`, `smaller.json`, `readout.json` | `step.json` | All pass once. With `--inductive` the outcomes are open, pass and open, respectively |
