# Declarative OpSpec semantics and legacy field mapping

This document describes the immutable `OpSpec` model in
[`spec_model/src/opspec`](../spec_model/src/opspec/) and maps every field of the legacy
`spec_io` JSON specification and launch binding to its meaning or rejection rule. The
mathematical definitions are independent pure Verus `spec fn`s over constructible Rust
data; no checker, search procedure, witness hint, simulation, digest or structural-match
predicate is part of the specification. This change does not broaden `certified`
acceptance.

## Canonical structure

`OpSpec` has four explicit dimensions:

| Dimension | Canonical fields | Meaning |
|---|---|---|
| Domain | `Domain { dims, scalars, buffers, constraints }` | Symbolic dimension bounds, scalar declarations and bindings, buffer storage/shapes, input value ranges, uniqueness invariants and explicit boolean input constraints. |
| Mathematics | `Math { outputs }` | One `OutputDef { target, body }` per output tensor. `body` is a typed generic `Expr` evaluated per output coordinate. |
| Numerics | `Numerics { mode, min_acc_dtype, require_finite, default_tolerance, output_tolerance }` | Comparison mode, required accumulator precision, finiteness obligation, explicit default tolerance and per-buffer output overrides. |
| Effects | `Effects { access, null_slot_protected }` | Per-buffer `In`/`Out`/`InOut` effect and protected outermost-axis slot predicate. |

`Expr` is generic expression data, not a fixed operator enum: exact `BoolLit`, `IntLit`,
`RealLit` (dyadic ideal real), `Dim`, `Scalar`, `Coord`, de Bruijn `Local`, flat
`Read` indexing into readable old-state tensors, `Length`, `If`, exact unary/binary
arithmetic and boolean operators, analytic real unary functions, `Cast`, `Quantize`,
`Decode`, finite `Reduce`, finite `Fold` recurrence and `Let`. Typing (`expr_sort`),
well-formedness (`well_formed`), domain assumptions, formula definedness, numeric/effect
obligations and satisfaction predicates are pure Verus definitions over this data. Value
storage words are exact bit patterns; ideal reals carry a cancellation-free magnitude used
by the `Magnitude` tolerance scale.

Satisfaction is layered:

- `well_formed`: structural validity, bound/shape/constraint typing, unique output
  definitions covering exactly all `Out`/`InOut` buffers, readable-reference restrictions,
  valid numerics policies and effect declarations.
- `input_domain_nonempty`: `well_formed` plus existence of a legal `InputState`
  satisfying all dimension, scalar, tensor, range, uniqueness and explicit constraint
  assumptions with positive buffer shapes.
- `formula_defined`: `well_formed`, event-defined constraints and valid typed reference
  values at every output coordinate for every legal input.
- `satisfies(spec, input, execution)`: `spec_valid` (`well_formed` ∧
  `input_domain_nonempty` ∧ `formula_defined`), `input_valid`, and `run_obligations`
  (`effects_satisfied` ∧ `acc_dtype_satisfied` ∧ `outputs_numeric_satisfied`).
- `behavior_satisfies_spec` is only a property of one fixed input-to-observation mapping.
  It is not the final concrete-PTX program theorem over every permitted execution; that
  theorem belongs to the PTX semantics layer.

## Legacy `OpSpec` field mapping

The legacy JSON schema is in [`spec_io/src/lib.rs`](../spec_io/src/lib.rs). The table maps
each field to the canonical model. Any unsupported construct is rejected by a thin
frontend; it is never silently dropped.

### Top-level fields

| Legacy field | Canonical meaning / disposition |
|---|---|
| `op_name` | Metadata only; absent from canonical `OpSpec` and never affects a proof obligation. |
| `dims` | Mapped to `Domain.dims` as dense zero-based IDs in declaration order. |
| `params` | Mapped to `Domain.buffers` and `Domain.scalars` in declaration order; dense IDs replace names. Buffer and scalar namespaces remain separate. |
| `numerics` | Mapped to `Numerics`; see the numerics table. |
| `math` | Mapped to `Math.outputs` by inlining the pure expression DAG into one output body/side-effect definition per output buffer, or rejected if it cannot be represented. Legacy intermediate node names do not become a trusted operator enum. |

### `dim` bounds

| Legacy field | Canonical meaning / disposition |
|---|---|
| `min` | `DimBound.min`; absent `min` maps to `0`. |
| `max` | `DimBound.max`; absent `max` must be made explicit by the frontend (no implicit unbounded symbolic dimension). |
| `eq` | Equality folded into `DimBound.min = DimBound.max = eq`; must be consistent with `min`, `max` and `multiple_of`, otherwise the input domain is empty and rejected. |
| `multiple_of` | `DimBound.multiple_of`; default `1`; zero is rejected by `dim_bound_well_formed`. |

### Buffer parameters

| Legacy field | Canonical meaning / disposition |
|---|---|
| buffer `name` | Mapped to a dense buffer ID; duplicate/empty names are frontend rejection errors. |
| `dtype` | `Storage` element encoding; integer storages yield exact integer reads and non-integer/quantized storages yield exact decoded ideal reals. |
| `shape` | `Vec<Extent>` exact symbolic extent expressions (`Const`, `Dim`, exact `Div`, `Cdiv`, `Add`, `Mul`, `CeilDiv`). Referenced dimension IDs must exist; divisors must be positive; exact division requires the dimension's equality or `multiple_of` guarantee. Shapes must be positive on every legal input. |
| `access` | `Effects.access`: `In` read-only input/old state, `Out` write-only output, `InOut` read old state and complete write of new state. |
| `null_slot_protected` | `Effects.null_slot_protected`; when true, physical writes to coordinates with outermost-axis index `0` are forbidden even when writing the old value. For `InOut` those protected bits must also remain equal to the old state bits. True on `In` is rejected as redundant. |
| `elem_invariant` (`Unique`, `UniqueExcept{value}`) | Mapped to `BufferDecl.elem_invariant`; allowed only on integer `In` buffers. `UniqueExcept` checks the sentinel is representable in the storage dtype. It constrains decoded integer values at distinct coordinates. |
| `value_range` | Mapped to `BufferDecl.value_range` exact dyadic closed range; allowed only on `In`/`InOut` buffers (rejected on `Out`, rejected if `lo > hi`). It constrains decoded input/old-state values. |
| `tolerance` | Per-output override, mapped into `Numerics.output_tolerance[buffer_id]`; forbidden on `In` buffers. See numerics table. |

### Scalar parameters

| Legacy field | Canonical meaning / disposition |
|---|---|
| scalar `name` | Dense scalar ID by declaration order; duplicate/empty names are rejected by the frontend. |
| `dtype` | `Storage` encoding for scalar input bits; integer dtypes produce integer reads, floating/quantized dtypes produce ideal real reads. |
| `binds_dim` | `ScalarDecl.binds_dim`; requires the decoded scalar value to equal the named dimension value; scalar dtype must be integer and the dimension ID valid. |
| `positive` | `ScalarDecl.positive`; requires decoded scalar value strictly greater than `0`. |
| `value_range` | `ScalarDecl.value_range`; exact dyadic closed range on decoded scalar values. |

### Numerics and tolerance

| Legacy field | Canonical meaning / disposition |
|---|---|
| `mode: exact_bitwise` | `Mode::ExactBitwise`: every output compares equal to the determined canonical storage bit encoding (`reference_bits`). Resolved policies must be `ExactBits`; bounded overrides are rejected as ambiguous. |
| `mode: exact_algebraic` | `Mode::ExactAlgebraic`: outputs use each resolved policy. `Bounded` is allowed only on non-integer output storages; integer outputs require `ExactBits` (a bounded tolerance on an integer output is rejected rather than ignored). |
| `min_acc_dtype` | `Numerics.min_acc_dtype`; must be `F16`, `Bf16` or `F32`. `acc_dtype_ok` requires the execution accumulator dtype to equal or dominate both fraction and exponent width of the required dtype. |
| `require_finite` | `Numerics.require_finite`; when true, every non-protected output bit word must be finite in its storage encoding and every reference value must be finite-storable (binary float references must fit finite range instead of overflowing on cast). |
| `tolerance` (absent/`null`) | **Rejected.** `Numerics.default_tolerance` must be `Some(policy)`; missing tolerance is never interpreted as an unbounded finite contract. |
| `abs_tol`, `rel_tol` | Exact nonnegative dyadic values in `TolerancePolicy::Bounded`; negative values are rejected by `policy_well_formed`. |
| `scale: exact` | `ToleranceScale::Exact`: `scale = |reference|`. |
| `scale: magnitude` | `ToleranceScale::Magnitude`: `scale = cancellation-free reference magnitude` accumulated from operand magnitudes. |
| `per-buffer tolerance` | `output_tolerance[buffer_id]` override; resolution is `override.or(default)`. Every output must resolve to a policy; no output obligation is skipped. |

For each non-protected output coordinate, `output_value_ok` requires either exact canonical
bits (`ExactBits`) or finite decoded storage value satisfying
`|observed - reference| <= abs_tol + rel_tol * scale` (`Bounded`). Both scales are defined
and tested.

### Effects and complete writes

| Legacy field | Canonical meaning / disposition |
|---|---|
| `math` output names / multi-output ports | Every `Out`/`InOut` buffer has exactly one `OutputDef`; duplicate targets, missing writable output definitions and `In` targets are rejected by `math_well_formed`. Secondary outputs (for example indices/scales/LSE-style extra buffers) are independent complete outputs. |
| `In` buffer | Readable old state; `effects_satisfied` requires physical write count `0` at every coordinate and final bits equal to input bits. |
| `Out` buffer | Readable reference definition; every unprotected in-bounds coordinate requires physical write count exactly `1`; out-of-bounds write count must be `0`. |
| `InOut` buffer | Readable old state and complete new state; every unprotected coordinate requires physical write count exactly `1` and numeric match to the new reference, even if the new mathematical value equals the old value. Protected coordinates require write count `0` and preserved old bits. |
| Protected location | `In` buffers are fully protected. `null_slot_protected` protects outermost coordinate `0`; writes are forbidden even if the written value equals the old value. Protected output coordinates are excluded from output-value comparison and write coverage. |

### Legacy `MathOp` variants

Legacy variants are not retained as a trusted operator enum. They lower to generic
expressions and output/effect declarations, or are rejected when the thin frontend cannot
prove a lossless translation.

| Legacy `MathOp` | Generic representation |
|---|---|
| `Pointwise` arithmetic/comparison/select | `Expr::Unary` / `Expr::Binary` / `Expr::If` over indexed reads and literals. `CastBf16/F16/F32` map to `Expr::Cast`; `Softcap`, `Scale`, analytic functions map to exact unary/binary expressions. |
| `Reduce` (`Sum`, `Max`, `Min`, `MeanSq`, `AbsMax`) | `Expr::Reduce` over a finite integer range; `MeanSq` composes `Reduce(Sum)` over squared values with real division and explicit epsilon. Negative or empty ranges are undefined and rejected by formula definedness where required. |
| `Contract` | `Expr::Reduce(Sum)` over the contraction axis with `Expr::Read` indexing of both operands and transposition expressed by index order; grouped/indexed contraction uses explicit index-buffer reads. |
| `Dequant` / `Quantize` | Explicit `Expr::Decode` and `Expr::Quantize` (finite nearest storage bits) plus `Expr::Cast`; no implicit numeric conversion. Block formats are frontend concerns and must expand to exact per-element scale/code expressions or be rejected. |
| `Attention` | Scaled dot-product attention expressed from `Read`, `Reduce`, `Fold`, `If` causal/window masks, analytic `Exp`, optional bias/sink terms and optional LSE output definition. No built-in operator oracle exists. |
| `ChunkedWy` | Recurrence expressed with `Expr::Fold` and explicit state `InOut` buffer definitions; unsupported shapes/fields are rejected by the frontend. |
| `CausalConv1d` | Sliding-window `Expr::Fold`/`Reduce` over indexed input/weight reads with explicit positions and `InOut`/protected null-slot effect semantics. |
| `Gather` / `Scatter` | Indexed `Expr::Read` with checked index values; scatter writes are represented by explicit output definitions and complete-write effects (protected/index invariants must be stated in the domain). |
| `Reshape` / `Transpose` / `Slice` / `Concat` | Symbolic `Extent` shape constraints plus flat index arithmetic in `Expr::Read` / `Expr::Length`; rank/shape mismatches are rejected by typing/definedness. |
| `TopK` | Explicit per-output definitions for values and indices using bounded reductions/folds and integer comparison/order expressions; not a trusted top-k oracle. |

### Legacy `LaunchBinding` fields

Launch binding remains separate from the mathematical `OpSpec` and is not broadened by
this change. The following fields are recorded so a thin frontend cannot silently drop a
launch constraint:

| Legacy field | Disposition |
|---|---|
| `entry`, `target_sm`, `block`, `grid` | Contract/launch data checked by the launch contract layer; not part of mathematical satisfaction. |
| `cuda_minor_version`, `static_smem_bytes`, `dynamic_smem_bytes`, `max_smem_limit`, `maxnreg` | Resource/ABI contract values; unsupported values must be rejected by the launch frontend rather than ignored. |
| `cluster_ctas`, `non_portable_cluster_optin`, `pdl`, `pdl_dependent` | Launch scheduling contract; must be validated by the contract layer and matched to the target hardware profile. |
| `arg_map`, `tensor_maps` | Parameter ordering and TMA descriptor bindings; tensor map geometry must be validated against the canonical buffer shape/storage. |
| `multi_gpu` | SPMD topology and symmetric view contract; outside the single-kernel mathematical `OpSpec` proof and must be validated explicitly by the multi-GPU contract layer. |

## Public cutover and residual trust

The enforced verification path is **PTX-only**: the legacy `--ir` structured input,
`--lifted` projection replay and legacy proof protocol are retired rather than wrapped in a
new façade over the old verifier. `spec_model` now carries the independent generic
specification semantics above; `certified` acceptance is not broadened to this generic
language in this change. The remaining trusted links are the thin syntax-to-`OpSpec`
frontend (if any), Verus/Z3, the checker/emitter proof and PTX/hardware semantics owners.
The reviewed hardware component handoff and removal of the five remaining `spec_model`
runtime helpers belong to the next hardware-owned change, not this specification seam.
