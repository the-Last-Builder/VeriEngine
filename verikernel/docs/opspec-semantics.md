# Declarative OpSpec semantics and legacy schema coverage audit

This document describes the immutable `OpSpec` model in
[`spec_model/src/opspec`](../spec_model/src/opspec/) and audits every legacy
`spec_io` JSON field against its canonical meaning or rejection rule. The audit is a semantic
coverage check: it ensures that accepted fields cannot be silently ignored. It is **not** a
compatibility layer or a promise that legacy inputs remain supported. The target verification
input is PTX plus a caller-fixed canonical `OpSpec` and `LaunchBinding`.

The mathematical definitions are independent pure Verus `spec fn`s over constructible Rust data.
No checker, search procedure, witness hint, simulation, digest, structural match, or historical
pass record is part of the specification. Machine-checked satisfiable examples and rejected
counterexamples for these definitions are verified in
[`certified/src/opspec_proof_tests.rs`](../certified/src/opspec_proof_tests.rs). This change does
not broaden `certified` acceptance.

## Canonical structure

`OpSpec` has four explicit dimensions:

| Dimension | Canonical fields | Meaning |
|---|---|---|
| Domain | `Domain { dims, scalars, buffers, constraints }` | Symbolic dimension bounds, scalar declarations and bindings, buffer storage/shapes, input value ranges, uniqueness invariants and explicit boolean input constraints. Every legal input must have positive buffer shapes and satisfy all constraints. The `dims`, `scalars` and `buffers` tables each have length at most `2^32`, matching the `u32` declaration IDs used by `InputState` and expressions; admitted indices round-trip losslessly through `u32` and oversized tables are rejected by `domain_well_formed`. |
| Mathematics | `Math { outputs }` | At least one `OutputDef { target, body }`; `body` is a typed generic `Expr` evaluated per output coordinate. Every `Out`/`InOut` buffer has exactly one definition and `In` buffers are never targets. |
| Numerics | `Numerics { mode, min_acc_dtype, require_finite, default_tolerance, output_tolerance }` | Comparison mode, required accumulator precision, finiteness obligation, explicit default tolerance and per-buffer output overrides. Missing default tolerance is rejected. |
| Effects | `Effects { access, null_slot_protected }` | Per-buffer `In`/`Out`/`InOut` effect and outermost-axis slot-0 write protection. Protection is allowed only on `InOut` buffers. |

`Expr` is generic expression data, not a fixed operator enum: exact `BoolLit`, `IntLit`,
`RealLit` (dyadic ideal real), `Dim`, `Scalar`, `Coord`, de Bruijn `Local`, flat `Read`
indexing into readable old-state tensors, `Length`, `If`, exact unary/binary arithmetic and
boolean operators, analytic real unary functions, `Cast`, `Quantize`, `Decode`, finite
`Reduce`, finite `Fold` recurrence and `Let`. Typing (`expr_sort`), well-formedness
(`well_formed`), domain assumptions, formula definedness, numeric/effect obligations and
satisfaction predicates are pure Verus definitions over this data. Storage words are exact bit
patterns; ideal reals carry a cancellation-free magnitude used by the `Magnitude` scale.

### Quantization, casts and exact bits

- `Storage::E2m1x2` coordinates count individual four-bit logical nibbles in low-nibble-first
  order inside each packed byte. It never counts packed bytes as coordinates.
- Integer `Cast`/`Quantize` use an explicit total saturating code selection: nearest integer,
  choosing the even integer on an exact midpoint, clamped to the storage range, then encoded as
  the unsigned value or two's-complement bit pattern for `I32`. There is no empty choice: for
  example `U8` preserves 200 and 255, negative real values saturate to code 0, and `I32` rounds
  -0.25 to code 0.
- Non-integer storage uses a nearest finite-code relation with sign preservation only for
  signed-magnitude floating formats (`F16`, `Bf16`, `F32`, `E4m3`, `E5m2`, `E2m1x2`) and an
  even-code tie-break. `nearest_ok` requires existence and uniqueness of that witness;
  `Cast`, `Quantize` and exact-bit encoding return undefined/fail when `nearest_ok` does not
  hold. Binary float casts separately reject overflow to infinity.
- `TolerancePolicy::ExactBits` additionally requires `reference_bits_defined`: integer outputs
  need a representable integer reference; non-integer outputs need a valid ideal real with a
  defined unique nearest code. Exact-bit comparison also requires a finite observed bit word.

## Satisfaction layers

- `well_formed`: structural validity, bound/shape/constraint typing, declaration-table
  `u32`-capacity bounds, nonempty output definitions, unique output definitions covering exactly
  all `Out`/`InOut` buffers, readable-reference restrictions, valid numerics policies and effect
  declarations. Protected `In`/`Out` declarations are rejected; protected `InOut` is allowed on
  positive-rank shapes.
- `input_domain_nonempty`: `well_formed` plus existence of a legal `InputState` satisfying all
  dimension, scalar, tensor, range, uniqueness and explicit constraint assumptions with positive
  buffer shapes.
- `formula_defined`: `well_formed`, event-defined constraints and valid typed reference values at
  every output coordinate for every legal input.
- `satisfies(spec, input, execution)`: `spec_valid` (`well_formed` ∧
  `input_domain_nonempty` ∧ `formula_defined`), `input_valid`, and `run_obligations`
  (`effects_satisfied` ∧ `acc_dtype_satisfied` ∧ `outputs_numeric_satisfied`).
- `behavior_satisfies_spec` is only a property of one fixed input-to-observation mapping. It is
  not the final concrete-PTX program theorem over every permitted execution; that theorem
  belongs to the PTX semantics layer.

For every output coordinate, including protected `InOut` coordinates, `output_value_ok` requires
either exact canonical bits (`ExactBits`) or a finite decoded storage value satisfying
`|observed - reference| <= abs_tol + rel_tol * scale` (`Bounded`). Both the `Exact` and
`Magnitude` scales are defined and tested. When `require_finite` is set, reference values must
also be finite-storable. For protected `InOut` coordinates, the independent physical obligations
(zero writes and preserved old bits) and the mathematical new-state obligation are both checked;
an execution cannot satisfy a formula that declares 9 for a protected coordinate whose preserved
old bits are 4.

## Legacy `OpSpec` field mapping (coverage audit)

The legacy JSON schema is in [`spec_io/src/lib.rs`](../spec_io/src/lib.rs). The tables below
record, for every field of the old schema, either its canonical mathematical/contract meaning or
the reason a thin frontend must reject it. Rejection is explicit; unsupported fields are never
dropped silently.

### Top-level fields

| Legacy field | Canonical meaning / disposition |
|---|---|
| `op_name` | Metadata only; absent from canonical `OpSpec` and never affects a proof obligation. |
| `dims` | Mapped to `Domain.dims` as dense zero-based IDs in declaration order. |
| `params` | Mapped to `Domain.buffers` and `Domain.scalars` in declaration order; dense IDs replace names. Buffer and scalar namespaces remain separate. |
| `numerics` | Mapped to `Numerics`; see the numerics table. |
| `math` | Mapped to `Math.outputs` by inlining pure expression DAG nodes into output definitions and effects. Legacy intermediate node names never become a trusted operator enum. Missing outputs, duplicate outputs, or unsupported constructs are rejected. |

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
| `dtype` | `Storage` element encoding; integer storages yield exact integer reads and non-integer/quantized storages yield exact decoded ideal reals through `Expr::Read`. A typed read of quantized storage is already decoded, not an integer bit code. |
| `shape` | `Vec<Extent>` exact symbolic extent expressions (`Const`, `Dim`, exact `Div`, `Cdiv`, `Add`, `Mul`, `CeilDiv`). Referenced dimension IDs must exist; divisors must be positive; exact division requires the dimension's equality or `multiple_of` guarantee. Shapes must be positive on every legal input. **Packed `E2m1x2` exception:** legacy storage extents count packed bytes, with two four-bit logical lanes per byte. Canonical coordinates count logical nibbles (low lane first). A frontend must therefore expand an `E2m1x2` storage extent along its last axis to `2 * extent` for readable logical tensors; copying legacy extents would drop a lane. Legacy output shape checking instead converts a logical last extent `K` to `ceil(K/2)` packed bytes and does not define the high nibble for odd `K`. Until an explicit padding contract exists, reject any `E2m1x2` configuration whose logical last extent is odd; for even logical widths map to `2 * packed_extent` logical coordinates in low-nibble-first order. **Protected rank-one packed rejection:** reject a legacy rank-one `E2m1x2` `InOut` buffer with `null_slot_protected=true` during conversion. Its only packed byte axis is both the protected outermost slot axis and the packed lane axis, so logical shape `[2 * extent]` would protect lane `[0]` only while `effects_satisfied` still requires a write to lane `[1]`, the high nibble of protected byte `0`. |
| `access` | `Effects.access`: `In` read-only input/old state, `Out` write-only output, `InOut` read old state and complete write of new state. |
| `null_slot_protected` | `Effects.null_slot_protected`; when true on `InOut`, physical writes to coordinates whose outermost-axis index is `0` are forbidden, old bits must be preserved, and the output formula remains checked at those coordinates. Legacy true on `In` is rejected as redundant; legacy true on `Out` is rejected because an unwritten `Out` location has no defined old-state justification or complete-write semantics. Legacy rank-one `E2m1x2` `InOut` with `null_slot_protected=true` is rejected by the packed conversion rule in `shape` above because coordinate-0 protection would cover only the low nibble of byte `0`. |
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
| `mode: exact_bitwise` | `Mode::ExactBitwise`: every resolved policy must be `ExactBits`; bounded overrides are rejected as ambiguous. |
| `mode: exact_algebraic` | `Mode::ExactAlgebraic`: outputs use each resolved policy. `Bounded` is allowed only on non-integer output storages; integer outputs require `ExactBits` (a bounded tolerance on an integer output is rejected rather than ignored). |
| `min_acc_dtype` | `Numerics.min_acc_dtype`; legacy validation accepts `F16` or `F32` (canonical `Storage` also supports `Bf16`). `acc_dtype_ok` requires the execution accumulator dtype to equal or dominate both fraction and exponent width of the required dtype. |
| `require_finite` | `Numerics.require_finite`; when true, every output bit word must be finite in its storage encoding and every reference value must be finite-storable (binary float references must fit finite range instead of overflowing on cast). |
| `tolerance` (absent/`null`) | **Rejected.** `Numerics.default_tolerance` must be `Some(policy)`; missing tolerance is never interpreted as an unbounded finite contract. |
| `abs_tol`, `rel_tol` | Exact nonnegative dyadic values in `TolerancePolicy::Bounded`; negative values are rejected by `policy_well_formed`. |
| `scale: exact` | `ToleranceScale::Exact`: `scale = |reference|`. |
| `scale: magnitude` | `ToleranceScale::Magnitude`: `scale = cancellation-free reference magnitude` accumulated from operand magnitudes. |
| `per-buffer tolerance` | `output_tolerance[buffer_id]` override; resolution is `override.or(default)`. Every output must resolve to a policy; no output obligation is skipped. |

### `MathOp` variants (field-level coverage)

Legacy variants are not retained as a trusted operator enum. Each row lists every legacy field
and its canonical expression or contract obligation; unsupported field combinations must be
rejected by the thin frontend rather than omitted.

| Legacy `MathOp` | Fields | Generic representation / rejection rule |
|---|---|---|
| `Pointwise` | `out`, `func`, `inputs`, `const_f64` | `out` is the output buffer definition (`Out`/`InOut`). `func` expands to `Expr::Unary`/`Binary`/`If`; `CastBf16`/`CastF16`/`CastF32` map to `Expr::Cast`; `Softcap`/`Scale` use `const_f64`; `Where` uses `If`; comparisons produce booleans; integer-only `FloorDiv`/`Mod` require integer inputs. `inputs` cover every read; arity/type mismatches are rejected. `const_f64` must be finite and converts to an exact dyadic `RealLit`. |
| `Reduce` | `out`, `input`, `kind`, `eps`, `axis`, `keepdims` | `kind` maps `Sum`/`Max`/`Min` to finite `Expr::Reduce`; `AbsMax` composes `Max` with `Abs`; `MeanSq` composes `Sum` of squares with division by extent and explicit `eps`. `axis` selects the reduced coordinate(s); `keepdims` determines the output shape mapping. Reduction ranges must be nonempty and positive under `Domain`; empty/undefined ranges and unsupported axes are rejected. |
| `Contract` | `out`, `lhs`, `rhs`, `transpose_rhs`, `lhs_index`, `rhs_index` | `out` is defined by `Expr::Reduce(Sum)` over the contraction extent with `Expr::Read` indexing; `transpose_rhs` swaps index roles; optional `lhs_index`/`rhs_index` gate terms via explicit index-buffer reads and domain constraints. Non-rectangular or unsupported grouped layouts are rejected. |
| `Dequant` | `out`, `codes`, `scales`, `format`, `tensor_scale` | `out` body expands `format` with direct typed reads and explicit block arithmetic. Quantized code and scale buffers (`E2m1x2`, `E4m3`, `Ue4m3`, `Ue8m0`) are read directly with `Expr::Read`, which already returns the exact decoded ideal-real value; wrapping such a read in `Decode` is ill-typed because `Decode` requires an `Int` bit code. Explicit `Expr::Decode` is reserved for integer bit-code expressions and is not applied to typed quantized reads. `Nvfp4Ue4m3B16` uses two logical `E2m1x2` nibbles per byte with `ue4m3` block scale per 16 elements; `Mxfp8Ue8m0B32` uses `e4m3` codes with `ue8m0` scale per 32 elements (`raw=0` denotes `2^-127`). Optional `tensor_scale` adds a read scale term. Packed widths/padding must satisfy the `E2m1x2` rule above; unsupported formats or odd padded widths are rejected. |
| `Attention` | `out`, `q`, `k`, `v`, `scale`, `causal`, `swa_window`, `varlen_cu_seqlens`, `out_lse`, `page_table`, `kv_lens`, `score_softcap`, `score_bias`, `sinks` | `out` is the attention output; `q`/`k`/`v` are reads; `scale` is an exact `RealLit`; `causal` and `swa_window` become explicit `If` masks over indices; `varlen_cu_seqlens` supplies per-sequence bounds; `page_table` maps key indices through a read page-table buffer; `kv_lens` bounds legal key indices and masks; `score_softcap` is an explicit analytic expression; `score_bias` is an additive read term; `sinks` adds explicit denominator terms; `out_lse` adds an independent output definition with its own complete write and numeric obligations. No field may be ignored; unsupported layouts are rejected. |
| `ChunkedWy` | `out`, `state_inout`, `u`, `w`, `q`, `a`, `k_tail_t`, `p`, `decay`, `seq_starts`, `seq_counts` | `out` is the primary output; `state_inout` must be `InOut` and has both old-state reads and a new-state output definition (including protected-coordinate agreement); recurrence maps to `Expr::Fold`; `u`/`w`/`q`/`a`/`k_tail_t`/`p`/`decay` are reads; `seq_starts`/`seq_counts` bound per-sequence recurrence ranges. Unsupported sequence/state layouts are rejected. |
| `CausalConv1d` | `out`, `state_inout`, `input`, `weight`, `slot_ids`, `positions`, `window`, `scale`, `null_slot_id` | `out` is the convolution output built from indexed `Read`/`Fold`/`Reduce` terms; `state_inout` is `InOut` with explicit old/new state definitions; `input`/`weight`/`positions` are reads; `slot_ids` is an integer `In` index buffer with effective `UniqueExcept{null_slot_id}` invariant (explicit or CausalConv1d default). `window` must be `>= 1` and bounds the finite window; `scale` is an exact `RealLit`. `null_slot_id` is representable only when it equals `0`, mapping to outermost-axis slot-0 protection; any nonzero `null_slot_id` is rejected because canonical protection is slot 0 only. The `slot_ids` uniqueness sentinel must equal `null_slot_id`. |
| `Gather` | `out`, `table`, `indices`, `axis`, `batch_dims` | `out` uses indexed `Expr::Read` into `table` selected by `indices`; `axis` is normalized, `batch_dims` fixes the leading batch coordinates. Index bounds must be encoded in `Domain` constraints or proved defined; unconstrained/out-of-range indices are rejected rather than silently allowed. |
| `Reshape` | `out`, `input`, `shape` | `shape` entries parse to `Extent`; `out` uses flat-index arithmetic over `input`; element-count equality and all extents must be positive and provable under `Domain`, otherwise rejected. |
| `Transpose` | `out`, `input`, `perm` | `perm` must be a complete permutation; `out` reads `input` with permuted coordinate order. Invalid permutations/rank mismatches are rejected. |
| `Slice` | `out`, `input`, `axis`, `start`, `end` | `axis` is normalized; `start`/`end` are symbolic extents; output shape is the sliced difference; reads add the start offset. Out-of-bounds/non-positive slices or unrepresentable symbolic lengths are rejected. |
| `Concat` | `out`, `inputs`, `axis` | `out` shape uses `Extent::Add` along `axis`; non-concat axes must match; each read applies the concatenation prefix offset. Empty inputs/rank mismatch are rejected. |
| `Scatter` | `out`, `base`, `indices`, `values`, `axis`, `batch_dims`, `mode`, `null_index` | `out` is a complete output definition; `base`/`indices`/`values` are reads; `mode=write` stores `values`, `mode=add` adds to `base`; `axis`/`batch_dims` map coordinates. Optional `null_index` is an explicit sentinel guarded by `If` and an index `UniqueExcept`/uniqueness domain invariant; colliding writes must be excluded by `Domain` or rejected. In-place `out == base` requires old-state reads and complete effects. |
| `TopK` | `out_values`, `out_indices`, `input`, `k`, `axis`, `largest` | `out_values` and `out_indices` are independent optional outputs with complete writes when present; `input` is read; `k` and `axis` bound the finite selection; `largest=true` selects descending order and `largest=false` ascending order via explicit reductions/folds. No stored top-k oracle is trusted; invalid `k`/`axis`/ordering combinations are rejected. At least one output must exist. |
| `Quantize` | `out_codes`, `out_scales`, `out_tensor_scale`, `input`, `format` | `out_codes` and `out_scales` are complete outputs, and optional `out_tensor_scale` is a third complete output when present; `input` is read; `format` expands `Nvfp4Ue4m3B16` or `Mxfp8Ue8m0B32` into explicit `Quantize`/`Decode`/`Cast` and exact block-scale arithmetic. `Quantize` produces integer bit codes; `Decode` applies only to such `Int` bit codes, while a typed `Read` of quantized storage is already a decoded real. Block packing must obey the `E2m1x2` nibble/padding rule; unsupported formats or odd padded logical widths are rejected. |

### Effects and complete writes

| Legacy field | Canonical meaning / disposition |
|---|---|
| `math` output names / multi-output ports | Every `Out`/`InOut` buffer has exactly one `OutputDef`; duplicate targets, missing writable output definitions and `In` targets are rejected by `math_well_formed`. Secondary outputs (for example indices/scales/LSE-style extra buffers) are independent complete outputs. At least one output definition is required; an empty mathematical contract is rejected. |
| `In` buffer | Readable old state; `effects_satisfied` requires physical write count `0` at every coordinate (and at every out-of-bounds coordinate) and final bits equal to input bits. |
| `Out` buffer | Readable reference definition; every in-bounds coordinate requires physical write count exactly `1`; out-of-bounds write count must be `0`. `null_slot_protected` is rejected on `Out`. |
| `InOut` buffer | Readable old state and complete new state; every unprotected coordinate requires physical write count exactly `1` and numeric match to the new reference, even if the new mathematical value equals the old value. |
| Protected `InOut` location | `null_slot_protected` protects outermost coordinate `0`: physical writes are forbidden even if the new value equals the old value, old bits are preserved, and the mathematical output definition still must agree with the final bits (which are the old bits). |
| Undeclared buffer ID | Physical write count must be `0` for every coordinate of every buffer ID outside the declared buffer table; undeclared writes make `effects_satisfied` false. |

### Legacy `LaunchBinding` fields

Launch binding remains separate from the mathematical `OpSpec` and is not broadened by this
change. The following fields are audited so a thin frontend cannot silently drop a launch
constraint. `LaunchBinding` has no `maxnreg` field.

| Legacy field | Disposition |
|---|---|
| `entry`, `target_sm`, `cuda_minor_version`, `block`, `grid` | Contract/launch data checked by the launch contract layer; not part of mathematical satisfaction. Target architecture and ABI values must match the selected hardware profile. |
| `static_smem_bytes`, `dynamic_smem_bytes`, `max_smem_limit` | Shared-memory and resource contract values; checked against the target profile; unsupported limits are rejected by the launch frontend rather than ignored. |
| `cluster_ctas`, `non_portable_cluster_optin`, `pdl`, `pdl_dependent` | Cluster and scheduling contract; validated by the contract layer and matched to target hardware capabilities. |
| `arg_map` | Positional parameter mapping from PTX parameters to `OpSpec` buffer/scalar names, `"zero"` or `tensor_maps` keys; complete coverage and ordering must match the program ABI or be rejected. |
| `tensor_maps` | TMA descriptor bindings; each `TensorMapBinding` has `buffer`, `box_dims`, `elem_strides`, `swizzle`, `interleave`, `oob_fill`. Geometry must validate against canonical buffer shape/storage. `interleave` other than `none` is rejected by tile-geometry validation; `swizzle` maps `none`/`b32`/`b64`/`b128`; `oob_fill` maps `zero`/`nan_request_zero_fma`. |
| `multi_gpu` | Multi-GPU SPMD contract with `world_dim`, `rank_param`, `buffer_views` (`local_slice`/`peer_table`/`multicast` with their `buffer` binding) and `sync_channels` (`max_ctas`, `epoch_param`, and `peer_mailbox`/`multicast_counter` parameters). Outside single-kernel mathematical `OpSpec` proof; must be validated explicitly by the multi-GPU contract layer, and unsupported views/channels are rejected. |

## Rust math frontend (`cli/src/math_frontend.rs`)

`verikernel-cli` exposes a thin, untrusted Rust-source frontend that freezes the canonical
generic `OpSpec` for author inspection. The frontend uses `syn` with default features
disabled and exactly `full` and `parsing` enabled. It parses ordinary Rust functions; it
never executes source text, never implements a replacement lexer or expression grammar, and
never interprets legacy `spec_io` JSON. The JSON input to the frontend is a manifest of
independent owner inputs, not a compatibility layer for the legacy operator schema.

The manifest owns the non-math dimensions and the output bindings:

- `dims`, `scalars` and `buffers` in declaration order define dense canonical IDs and the
  declaration names retained for inspection. Names are strict ASCII snake_case, do not
  collide with whitelisted primitive names, are unique per table, and buffers and scalars
  are disjoint from each other and from function names. Dimension bounds are all explicit.
- Buffer shapes use the tagged `ExtentSpec` spelling for every canonical extent variant
  (`const`, `dim`, `div`, `cdiv`, `add`, `mul`, `ceil_div`); dimension references, positive
  divisors and the dimension-divisibility guarantee for exact `div` are checked before
  lowering. Range minimums round toward negative infinity and maximums toward positive
  infinity; nonnegative tolerance values round down. This matches the directed conversion
  rule in [the serialization boundary](tcb-and-audit.md).
- Structural declaration, reference, range, uniqueness, protection, output-coverage and
  numeric-policy rules mirror the canonical `well_formed` obligations. For example, an `in`
  buffer cannot be an output target, `value_range` is rejected on `out`, protection is
  rejected on non-`in_out` buffers, `UniqueExcept` sentinels must be representable, integer
  outputs require `ExactBits`, `exact_bitwise` rejects bounded policies, and a missing
  tolerance is never accepted as unbounded.
- `outputs` maps each writable buffer to one Rust function; `constraints` names Rust
  boolean functions evaluated over declared buffers and scalars.

The Rust source accepts only top-level unqualified pure functions with explicit return types
from the whitelist `Matrix`, `&Matrix`, `bool`, `i64` and `f64`. `Matrix` parameters bind
rank-two manifest buffers; scalar parameters bind manifest scalars whose storage sort matches
(`i64` for integer storage, `f64` for non-integer storage). Primitive type spellings select exact
mathematical canonical sorts: integer expressions use unbounded canonical integers and
floating expressions use ideal real arithmetic, not Rust machine overflow or rounding.
Helper parameters may use the same whitelisted scalar types, including `bool`. Every source
function must be reachable from a manifest output or constraint through acyclic direct calls;
function and binding names that collide with whitelisted primitives or function names are
rejected.

Accepted expression forms are immutable `let` bindings without shadowing, blocks whose final
expression yields the value, total `if`/`else` conditions, parentheses, boolean/integer/float
literals (`i64`/unsuffixed integers and `f64`/unsuffixed floats only), direct binding and
scalar references, rank-two matrix indexing `a[flat]` or row-major `a[(row, col)]`,
`.rows()`/`.cols()` shape queries, unary `-`/`!`, binary arithmetic/comparison/`&&`/`||`,
`sum(lo..hi, |k| body)`, `fold(lo..hi, init, |acc, k| body)`,
`scan(lo..hi, init, |acc, k| body)`, and `Matrix::from_fn([rows, cols], |i, j| body)` as the
tail of a `Matrix`-returning output function. `sum` lowers to finite `Expr::Reduce(Sum)`;
`fold` and `scan` lower to finite `Expr::Fold`, binding index as `Local(0)` and accumulator
as `Local(1)`, and `scan` returns the final recurrence accumulator. The `Matrix::from_fn`
dimensions must structurally match the target buffer's declared shape extents; row and column
callbacks bind `Coord(0)` and `Coord(1)`. A scalar-returning output function broadcasts its
expression over the target buffer coordinates. Helper calls lower to nested `Expr::Let`
bindings in source argument order, preserving call-by-value definedness; Matrix helper
parameters must be passed declared buffer parameters.

Whitelisted free math calls map to explicit canonical nodes: `abs`, `floor`, `to_real`,
`to_int`, `sqrt`, `exp`, `tanh`, `silu`, `sigmoid`, `gelu`, `sin`, `cos`, `log`, `rsqrt`,
`min`, `max`, `floor_div`, `floor_mod`, `cast_<storage>`, `quantize_<storage>` and
`from_bits_<storage>` for the canonical storage spellings (`u8`, `u16`, `u32`, `i32`, `u64`,
`f16`, `bf16`, `f32`, `e4m3`, `e5m2`, `e2m1x2`, `ue4m3`, `ue8m0`). `cast_*` and `quantize_*`
take an integer or real operand; `from_bits_*` takes an integer bit word and yields the
storage sort. Boolean arithmetic, non-boolean conditions, mismatched callback signatures,
`as` casts, named constants (`const`/`static`/`use` and paths such as `PI`), qualified paths
other than the `Matrix::from_fn` tail, field access, mutation, loops, `match`, macros, arrays
and tuples outside their whitelisted positions are rejected. Integer `/` and `%` are rejected
because Rust truncates them while canonical integer operations are explicit floor operations
available through `floor_div` and `floor_mod`. Non-`f64` float suffixes, unsupported integer
suffixes, out-of-range integer literals and non-finite float literals are rejected.

The frontend preserves mathematical direction: operand order in binary nodes is the source
order, comparison directions are not rewritten, unary negation and subtraction remain
distinct, and Rust `f64` literals convert to the exact binary64 value in ideal-real
arithmetic (for example `0.1` becomes `3602879701896397 * 2^-55`). All diagnostics for the
source and manifest are collected deterministically and malformed source, malformed manifest
JSON and semantic rejections are separate frontend errors; the frontend emits no `PASS`,
`FAIL` or `INCONCLUSIVE` verdict and cannot authorize assembly or artifact attribution.

`FrozenOpSpec` carries the canonical immutable `OpSpec` values plus declaration names.
`to_json_value()` and `to_json_pretty()` render a deterministic inspection projection with
all four dimensions (`domain`, `math`, `numerics`, `effects`) and the format tag
`verikernel.opspec.frozen.v1`. That projection is for inspection and freezing only; it is not
a proof-carrying wire format and is not read by the certified acceptance path.

The syntax-to-`OpSpec` conversion remains a trusted boundary if a proof is attributed to the
original Rust source: `syn` does not prove type inference, constant meaning, or helper
inlining equivalence, and this frontend is not Verus-verified. Its accepted source subset is
an untrusted frontend convenience, not a guarantee that every Rust program is accepted. Finite reduction and
recurrence nonemptiness/definedness obligations (`sum` requires `lo < hi`, `fold`/`scan`
require `lo <= hi`, and undefined operations such as division by zero are rejected by
`formula_defined`) remain canonical specification obligations. Only the explicit subset above
is accepted; other canonical expression variants (for example non-sum `ReduceKind`s or
arbitrary-rank matrix indexing) are not produced by source syntax yet.

## Public cutover and residual trust

The current repository still accepts the legacy CLI inputs (`--ir`, `--proof`) and
`verify --lifted`; those paths are unchanged by this specification change.
`verify --lifted` only replays the safety, numeric and functional projections and its `PASS`
does not authorize assembly, artifact attribution or a VeriEngine candidate. `certified`
acceptance is not broadened to the generic `OpSpec` language in this change.

The planned cutover — not yet enforced in this tree — is **PTX-only** input routed through the
shared generic semantics, retiring legacy `--ir`, `--lifted` projection replay and the legacy
proof protocol rather than wrapping them in a new façade. The remaining trusted links are the
untrusted syntax-to-`OpSpec` frontend boundary, Verus/Z3, the checker/emitter proof and the
PTX/hardware semantics owners. The reviewed hardware component handoff and removal of the five
remaining `spec_model` runtime helpers have landed: executable helpers and their refinement
proofs live in `certified`, and the specification crates remain declarative. Other obsolete
dependencies from the earlier architecture remain outside this seam and must be retired
explicitly rather than relied on here.
