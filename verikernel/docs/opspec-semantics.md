# Declarative OpSpec semantics and Rust math frontend

This is the **current reference** for semantic preservation and the inspection frontend. The [approved math authoring contract](../../docs/verikernel.md#verimath-and-authoring) replaces source interpretation with ordinary Rust construction. Preserve the obligations and counterexamples below, not a second authoring language.

The mathematical contract is the immutable `OpSpec` data in [verimath/model/src/opspec](../../verimath/model/src/opspec/) together with pure Verus `spec fn` definitions. No checker predicate, search procedure, simulation, digest or historical pass record is part of the specification. Machine-checked satisfiable examples and rejected counterexamples are in [verimath/check/src/opspec_proof_tests.rs](../../verimath/check/src/opspec_proof_tests.rs); single-thread trace and memory-effect examples are in [check/src/effects_tests.rs](../check/src/effects_tests.rs). The current CLI freezes this data for inspection only; no executable verification or issuance path consumes it.

## Canonical structure

`OpSpec` has four explicit dimensions:

| Dimension | Canonical fields | Meaning |
|---|---|---|
| Domain | `Domain { dims, scalars, buffers, constraints }` | Symbolic dimension bounds, scalar declarations, buffer storage and shapes, input value ranges, uniqueness invariants and boolean input constraints. Every legal input has positive buffer shapes and satisfies all constraints. The `dims`, `scalars` and `buffers` tables each have at most `2^32` entries so admitted indices round-trip through `u32`; oversized tables are rejected. |
| Mathematics | `Math { nodes, outputs }` | Constraints and output formulas share one topologically ordered node table. Each `OutputDef { target, body }` selects a result evaluated per output coordinate. There must be at least one output. Every `Out` or `InOut` buffer has exactly one definition; `In` buffers are never targets. |
| Numerics | `Numerics { mode, min_acc_dtype, require_finite, default_tolerance, output_tolerance }` | Comparison mode, required accumulator precision, finiteness obligation, explicit default tolerance and per-buffer output overrides. A missing default tolerance is rejected. |
| Effects | `Effects { access, null_slot_protected }` | Per-buffer `In`/`Out`/`InOut` effect and outermost-axis slot-0 write protection. Protection is allowed only on positive-rank `InOut` buffers. |

`Domain` bounds are `DimBound { min, max, multiple_of }` with `multiple_of > 0` and `min <= max`; a legal dimension value satisfies `min <= d <= max` and divisibility. `Extent` expressions are exact (`Const`, `Dim`, exact `Div`, `Cdiv`, `Add`, `Mul`, `CeilDiv`). `ScalarDecl` carries storage, optional `binds_dim` (integer scalar equal to a declared dimension), `positive` and an optional closed `CoreValueRange`. `BufferDecl` carries storage, shape, optional value range and optional integer uniqueness invariant (`Unique` or `UniqueExcept(value)`); value ranges apply only to readable `In`/`InOut` buffers, and uniqueness invariants apply only to integer `In` buffers with a representable sentinel.

`Expr` is generic expression data rather than a fixed operator enum: boolean, integer and dyadic `RealLit`, `Dim`, `Scalar`, `Coord`, de Bruijn `Local`, finite `At`, flat `Read` into readable old-state tensors, `Length`, `If`, exact unary/binary arithmetic and boolean operations, analytic real functions, `Cast`, `Quantize`, `Decode`, finite `Reduce`, finite `Fold` recurrence and `Let`. Typing (`expr_sort`), well-formedness (`well_formed`), domain assumptions, formula definedness, numeric/effect obligations and satisfaction predicates are pure Verus definitions over this data. Storage words are exact bit patterns; ideal reals carry a cancellation-free magnitude used by the `Magnitude` tolerance scale.

`ValueId { node, output }` selects a result in this table, not a buffer or a physical register. The scalar primitives have one result, at output zero. At most `2^32` nodes fit. Every operand must refer to a strictly earlier node, including in an unselected branch. `expr_sort` checks both arms and the local scope of each use. `eval_expr` binds the operator's own table and evaluates a node under its current coordinate and local bindings. Reusing a node does not freeze its value across loop iterations.

`At { value, extent, index }` applies a rank-one formula to a coordinate. First evaluate `index` in the surrounding coordinates and locals. A non-integer, undefined, negative or out-of-domain index is invalid, even if `value` ignores its coordinate. Otherwise evaluate the original producer with that one coordinate, keeping the same lexical locals. This is not a buffer read and cannot turn a computed value into an old-state port.

`Reduce` and `Fold` use the same finite recurrence. A seedless reduction requires at least one term; it starts with the first term and combines each subsequent one, even for `All` and `Any`. A fold exposes the index and accumulator to its step and returns the initial value for an empty range. Both reject reversed bounds. A `Let` evaluates its argument even if the body ignores it. In contrast, `If`, `And` and `Or` do not evaluate an unselected operand.

### Defined ideals, quantization and exact bits

- Integer expressions use unbounded mathematical integers with explicit floor `floor_div` and `floor_mod`; `/` and `%` in source code are not silently mapped to these.
- Real expressions denote exact mathematical values. `sqrt` rejects a negative argument; `log` and `rsqrt` require a positive argument. Division and floor-modulo reject zero divisors. Undefined subexpressions propagate, and `If` evaluates only its selected branch. `formula_defined` requires every output reference to be defined on every legal input; singularities cannot be hidden by filtering the input domain.
- `Storage::E2m1x2` coordinates count individual four-bit logical nibbles in low-nibble-first order inside each packed byte, never packed bytes as coordinates. Because logical lanes share physical bytes, a rank-one protected `E2m1x2` `InOut` shape of extent two cannot satisfy both zero writes at protected slot 0 and the required physical write at unprotected lane 1 (`lemma_packed_rank_one_protected_two_lane_conflict`).
- Integer `Cast`/`Quantize` use a total saturating nearest-even code selection: round to the nearest integer, choose the even integer at an exact midpoint, clamp to the storage range, then encode unsigned or two's-complement (`I32`). For example, `U8` preserves 200 and 255, negative real values saturate to code 0, and `I32` rounds `-0.25` to code 0.
- Non-integer storage uses a nearest finite-code relation with sign preservation for signed-magnitude floating formats (`F16`, `Bf16`, `F32`, `E4m3`, `E5m2`, `E2m1x2`) and an even-code tie-break. `nearest_ok` requires existence and uniqueness of that nearest code; `Cast`, `Quantize` and exact-bit encoding are undefined when `nearest_ok` does not hold. Binary float casts reject overflow to infinity.
- `TolerancePolicy::ExactBits` additionally requires `reference_bits_defined`: integer references must be representable and non-integer references must have a defined unique nearest code. Exact-bit comparison also requires a finite observed bit word.

The [expression evaluator](../../verimath/model/src/opspec/expr.rs) uses one graph for native points and [completed quantities](../../verimath/model/src/opspec/value/quantity.rs). Each real carries both its ideal value and a magnitude for cancellation-sensitive policies. When both are points, evaluation can use the compact `Number` representation; otherwise it keeps both completed values. Point availability is **not** a condition on `sqrt`, `rsqrt`, `exp`, `log`, `tanh`, `silu` or `sigmoid`. `sin`, `cos` and `gelu` still use partial native series: they require a point argument and the relevant native witnesses.

For example, `exp(-1 / sqrt(128))` is defined and positive without native root or exponential witnesses. [Point agreement](../../verimath/model/src/analysis/native.rs) recovers the original Taylor interpretation whenever both points exist. [Arithmetic and storage agreement](../../verimath/model/src/opspec/value/quantity/agreement.rs) connects exact arithmetic, cancellation scales, casts and finite-code policies across representations. A missing physical word cannot match a completed ideal, even when that ideal has no native point. These facts concern the reference: [finite interval checks](architecture.md#analytic-rounding) still have to establish the implementation's actual numerical error.

## Satisfaction layers

[`index_outputs`](../../verimath/check/src/graph.rs) checks the node order, projections, effects and output coverage once. The result maps each writable buffer to its definition in the submitted output table, including protected `InOut` buffers. A structural error rules out `well_formed`; success still leaves scoped typing, input and numerical declarations and semantic obligations to prove.

- `well_formed`: structural validity, typed bounds/shapes/constraints, declaration-table `u32` capacity, nonempty output definitions, unique definitions covering exactly all `Out`/`InOut` buffers, readable-reference restrictions, valid numeric policies and effect declarations. Protected `In`/`Out` declarations are rejected; protected `InOut` is allowed on positive-rank shapes.
- `input_domain_nonempty`: `well_formed` plus existence of a legal `InputState` satisfying all dimension, scalar, tensor, range, uniqueness and explicit constraint assumptions with positive buffer shapes.
- `formula_defined`: `well_formed`, defined constraints, and a defined typed reference value at every output coordinate for every legal input.
- `satisfies(spec, input, execution)`: `spec_valid` (`well_formed` and `input_domain_nonempty` and `formula_defined`), `input_valid`, and `run_obligations` (`effects_satisfied` and `acc_dtype_satisfied` and `outputs_numeric_satisfied`).
- `behavior_satisfies_spec` describes one fixed input-to-observation mapping. The [program theorem](../model/src/satisfaction.rs) `kernel_satisfies_spec` quantifies independently over every physical binding and joint choice stream of the declared grid. Its `run_obligations` apply to one synchronized observation with all store occurrences, not to one local output per thread. The ideal formula and the numerical policy apply to the same execution.

### Numeric obligations

`mode` is `ExactAlgebraic` or `ExactBitwise`. `ExactBitwise` requires every resolved policy to be `ExactBits`; `ExactAlgebraic` allows `Bounded` only for non-integer output storage, while integer outputs require `ExactBits`. `min_acc_dtype` must be a floating accumulator type, and `acc_dtype_ok` requires an execution accumulator to equal or dominate both fraction and exponent width. `default_tolerance` is mandatory (`Some(policy)`); per-output `output_tolerance[buffer_id]` overrides it, and every output must resolve to a policy. Missing tolerance is never interpreted as an unbounded finite contract.

For every output coordinate, including protected `InOut` coordinates, `output_value_ok` requires either exact canonical bits (`ExactBits`) or a finite decoded storage value satisfying `|observed - reference| <= abs_tol + rel_tol * scale` (`Bounded`). `ToleranceScale::Exact` uses `|reference|`; `ToleranceScale::Magnitude` uses a cancellation-free reference magnitude accumulated from operand magnitudes. When `require_finite` is set, the observed bit word must be finite and the reference value must also be finite-storable. Policies require nonnegative `abs_tol` and `rel_tol`.

### Effect obligations

Physical write counts are independent of mathematical equality:

- `In`: zero writes at every coordinate and out-of-bounds coordinate, and final bits equal the input bits.
- `Out`: exactly one physical write at every in-bounds coordinate and zero outside; `null_slot_protected` is rejected on `Out`.
- `InOut`: every unprotected coordinate requires exactly one physical write and numeric match to the new reference, even when the new value equals the old value.
- Protected `InOut` coordinate (outermost index 0): zero physical writes even when the new value equals the old value, old bits preserved, and the mathematical output formula still checked against the final bits.
- Undeclared buffer IDs and out-of-shape coordinates require zero physical writes.

### Machine-checked examples and counterexamples

The verified examples in `verimath/check/src/opspec_proof_tests.rs` establish both acceptance and rejection boundaries, including:

- empty input domain rejected and undefined input reads rejected;
- empty math rejected, missing tolerance rejected, undefined reference rejected;
- bounded tolerance satisfied at loose/magnitude settings and failed when tightened or when `Exact` scale is used inconsistently;
- wrong output, missing `Out`/`InOut` store, undeclared buffer write, insufficient accumulator precision and protected `Out` declaration rejected;
- protected `InOut` write rejected while matching preserved bits with a matching formula succeeds, and a protected coordinate whose formula disagrees with preserved old bits fails;
- integer quantization/cast boundaries for `U8` and `I32`.

`check/src/effects_tests.rs` verifies a protected first element of a two-word `InOut` vector broadcast to the second element: the correct single store satisfies access and coverage, while omitting the store, writing the protected target twice, writing the protected target again with identical bytes and writing the first unowned byte are all rejected. Each example is named by its `check_*` or `lemma_*` function in the corresponding file.

## Typed Rust functions

Use [`verimath`](../../verimath/api/src/lib.rs) for static tensors, pointwise functions and finite recurrences. The attribute derives interface fields from the arguments and return positions. Rust compiles the body, so helpers are ordinary function calls. `freeze` executes the function once and owns the resulting `OpSpec`. A call to `with` borrows only that graph’s positions under a fresh lifetime. Custom projections with a missing position, wrong direction, rank or element return an error before the callback runs. Ports identify storage positions; `math()` projects the actual old and result nodes, even when storage is shared.

```rust
use verimath::{function, Contract, Real, Tensor, Value};

#[function(outputs(y, next = state))]
fn advance(x: Value<Real, 1>, state: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let sum = x + state;
    (sum * sum, sum)
}

let v = Tensor::f32([16]);
let op = advance::freeze(advance::Tensors { x: v, state: v, y: v }, Contract::exact_bits())?;
op.with(|p| assert_eq!(p.ports().state.location(), p.ports().next.location()))?;
```

`next = state` binds two values to one `InOut` buffer, not two pointer arguments. Other results have independent declarations. Shapes are checked before a pointwise operation is published. Rank-zero inputs are scalar parameters; use `broadcast_like` explicitly to share one over a tensor. A tensor format and the ideal element kind are distinct. Construction does not prove that an output is exactly encodable, that an input domain is inhabited or that any program implements the function.

For a vector `x`, `x.indices()` gives its zero-based mathematical coordinates without loading any elements. `x.indices_in(n)` uses the same lexical scope with a different positive result extent, for example 128 outputs from inputs of lengths 512 and 256. No shape-only buffer or extra launch parameter is needed. `x.at(i)` takes its shape from `i`, but each index must be defined and inside the domain of `x`. For a rank-one real `x`, `x.sum()` produces a one-element vector. `x.prefix_sum()` retains shape and includes the current coordinate. `initial.fold(0..17, |i, acc| acc + x.at(i))` uses the seed's shape, including when the range is empty. An inner closure can capture an outer accumulator; a step-local handle cannot escape its lexical owner. Authoring builds one body per operation, not one copy per element. The checker still has to establish formula definedness and correspondence to the actual physical recurrence.

The inspector below is separate. Its manifest language is not an alternative source of approval for a typed function.

## Rust math frontend and manifest

`verikernel-cli` exposes a thin, untrusted frontend in [cli/src/math_frontend.rs](../cli/src/math_frontend.rs) that freezes the canonical `OpSpec` for inspection. It uses `syn` with default features disabled and exactly `full` and `parsing`; it never executes source text and never implements a custom lexer or expression parser. The manifest is the operator input schema and is decoded directly into the canonical types.

The manifest owns the non-math dimensions and output bindings; all structs and tagged variants deny unknown fields:

- `dims` declares explicit `{name, min, max, multiple_of}` bounds (no implicit unbounded maximum).
- `scalars` declares `{name, dtype, binds_dim?, positive?, value_range?}`.
- `buffers` declares `{name, dtype, shape, access, value_range?, elem_invariant?, null_slot_protected?}` in declaration order. `shape` entries are tagged `ExtentSpec` variants (`const`, `dim`, `div`, `cdiv`, `add`, `mul`, `ceil_div`); dimension references, positive divisors and the dimension's divisibility guarantee for exact `div` are checked before lowering.
- `outputs` maps each writable buffer to one Rust function; optional `constraints` names boolean functions over declared buffers and scalars.
- `numerics` declares `mode`, `min_acc_dtype`, `require_finite`, mandatory `default_tolerance` (`bounded` with `abs_tol`, `rel_tol`, `scale`; or `exact_bits`) and optional `output_tolerance` overrides `{buffer, policy}`. Overrides only target writable buffers and cannot repeat. Structural reference, range, uniqueness, protection, output-coverage and numeric-policy rules mirror `well_formed`. Names are strict ASCII snake_case identifiers, unique per table, and cannot collide with whitelisted primitive or function names.

The Rust source accepts only top-level unqualified pure functions with explicit return types from `Matrix`, `&Matrix`, `&[f64]`, `bool`, `i64` and `f64`. `Matrix` parameters bind rank-two manifest buffers; `&[f64]` binds a read-only rank-one F32 input and may be indexed only by an unsuffixed integer literal. Scalar parameters bind manifest scalars whose storage sort matches (`i64` for integer storage, `f64` for non-integer storage); boolean parameters cannot bind a scalar because `OpSpec` has no boolean storage. Helper functions may take `bool` and scalar arguments and must be reachable from an output or constraint through acyclic direct calls.

Accepted expression forms are immutable `let` bindings without shadowing; blocks whose final expression is the value; total `if`/`else`; parentheses; boolean, integer and float literals (unsuffixed or `i64` integers in range, unsuffixed or `f64` finite floats); direct binding and scalar references; rank-two matrix indexing `a[flat]` or row-major `a[(row, col)]`, where a tuple index wraps row and column in `Let` bindings and an in-expression `If` that guards both axes before the flat read so an invalid tuple is undefined rather than broadening the domain; `.rows()`/`.cols()`; unary `-`/`!`; binary arithmetic, comparisons and `&&`/`||`; `sum(lo..hi, |k| body)`, `fold(lo..hi, init, |acc, k| body)` and `scan(lo..hi, init, |acc, k| body)`; and `Matrix::from_fn([rows, cols], |i, j| body)` as the tail of a `Matrix`-returning output function. `sum` lowers to finite `Expr::Reduce(Sum)`; `fold`/`scan` lower to finite `Expr::Fold`, with index as `Local(0)` and accumulator as `Local(1)`, and `scan` returns the final accumulator. `Matrix::from_fn` dimensions must structurally match the declared output shape (constants, `.rows()`/`.cols()`, local shape aliases, or `+`/`*` of these); row and column callbacks bind `Coord(0)` and `Coord(1)`. A scalar-returning output function broadcasts its expression over the target coordinates and must match the target storage sort.

Whitelisted free calls map to explicit canonical nodes: `abs`, `floor`, `to_real`, `to_int`, `sqrt`, `exp`, `tanh`, `silu`, `sigmoid`, `gelu`, `sin`, `cos`, `log`, `rsqrt`, `min`, `max`, `floor_div`, `floor_mod`, `cast_<storage>`, `quantize_<storage>` and `from_bits_<storage>` for the canonical storage spellings (`u8`, `u16`, `u32`, `i32`, `u64`, `f16`, `bf16`, `f32`, `e4m3`, `e5m2`, `e2m1x2`, `ue4m3`, `ue8m0`). Helper calls lower to nested `Expr::Let` bindings in source argument order, preserving call-by-value definedness; matrix helper parameters must be declared buffer parameters. Boolean arithmetic, non-boolean conditions, mismatched callback signatures, `as` casts, named constants (`const`/`static`/`use` and paths such as `PI`), qualified paths other than the `Matrix::from_fn` tail, field access, mutation, loops, `match`, macros, arrays and tuples outside whitelisted positions are rejected. Integer `/` and `%` are rejected; non-`f64` float suffixes, unsupported integer suffixes, out-of-range integer literals and non-finite float literals are rejected. All source and manifest diagnostics are collected deterministically; malformed source, malformed manifest JSON and semantic rejections are separate frontend errors. The frontend emits no verdict and cannot authorize assembly or artifact attribution.

### Directed numeric conversion

`cli/src/dyadic.rs` converts manifest `f64` values to `CoreDy` and keeps mathematical direction:

- Range minima round toward negative infinity and maxima toward positive infinity. Exact shortest-decimal representations are preserved; otherwise the binary64 value moves one step outward (`f64::MAX` maps to the finite dyadic `2^1024`). A range is rejected if endpoints are non-finite or `min > max`.
- Nonnegative tolerance values (`abs_tol`, `rel_tol`) round down (inward) so rounding never grants a larger budget.
- Rust `f64` literals convert to the exact binary64 value in ideal-real arithmetic (for example `0.1` becomes `3602879701896397 * 2^-55`), including subnormals; signed zero normalizes to zero.
- `serde_json` must keep `float_roundtrip` enabled so parsing a decimal does not silently move a bound or tolerance; keep endpoint direction and tolerance direction on every conversion ([Lesson 60](../../lessons.md#60-json-rounding-of-bounds)).

`FrozenOpSpec` carries the canonical immutable `OpSpec` plus declaration names. `to_json_value()` and `to_json_pretty()` render a deterministic inspection projection with all four dimensions and the format tag `verikernel.opspec.frozen.v1`. That projection is for inspection and freezing only; it is not a proof wire format and no proof path reads it. The syntax-to-`OpSpec` conversion remains a trusted boundary if a proof is ever attributed to the original Rust source: `syn` does not prove type inference, constant meaning or helper-inlining equivalence, and the frontend is not Verus-verified. Only the explicit accepted subset is supported; unsupported or ambiguous input is rejected rather than approximated.
