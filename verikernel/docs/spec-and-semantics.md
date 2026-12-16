# Specification & Verification Semantics

## Declarative Operator Specification (`OpSpec`)

An `OpSpec` JSON document (`verikernel/verifier/src/spec/mod.rs`) defines the mathematical contract of an operator independently of any PTX implementation:

- `op_name`: Operator identifier.
- `dims`: Symbolic dimension bounds (`eq`, `min`, optional `max` with `None` for unbounded symbolic dynamic dimensions, `multiple_of`). Buffer shapes and launch grids accept symbolic `ShapeDimExpr` arithmetic expressions (`Const`, `Sym`, `Add`, `Mul`, `DivConst`, `CeilDiv`), validated for satisfiability and single-source shape inference via `OpSpec::infer_shapes` / `OpSpec::validate`.
- `params`: Ordered formal operator parameters:
  - `buffer`: `name`, `dtype` (`f32`, `f16`, `bf16`, `e4m3`, `e5m2`, `e2m1x2`, `ue4m3`, `ue8m0`, `u8`, `u16`, `u32`, `i32`, `u64`), `shape` (integer constants, symbolic `dims`, or `ShapeDimExpr` expressions), `access` (`in`, `out`, `in_out`), `null_slot_protected` (when `true`, `null_slot_id` and any out-of-range slot `>= n_slots` must never be read for history taps or mutated), optional `elem_invariant` (`{"kind": "unique"}` or `{"kind": "unique_except", "value": 0}` on immutable integer `in` index buffers; single-step decode `causal_conv1d.slot_ids` defaults to `unique_except(null_slot_id)`, checked dynamically in `eval_op_spec` and discharged as 2-instance `QF_LIA` congruence/injectivity axioms for indirect global DRF), optional `value_range` (`{"min": f64, "max": f64}` input-domain precondition on `in`/`in_out` buffers, validated statically against dtype finite limits and checked dynamically in `eval_op_spec`), and optional per-output `tolerance` (`ErrorTolerance` override on `out`/`in_out` buffers).
  - `scalar`: `name`, `dtype` (non-`e2m1x2`), optional `binds_dim` (links scalar parameter to a symbolic `dims` entry), `positive`, and optional `value_range` (`{"min": f64, "max": f64}` precondition validated against dtype limits, `positive`, and `binds_dim`).
- `numerics`:
  - `mode`: `exact_bitwise` or `exact_algebraic`.
  - `min_acc_dtype`: Minimum floating-point accumulator precision (`f16` or `f32`).
  - `require_finite` checks for nonfinite outputs. An explicit input range or output tolerance activates strict overflow checks. With no explicit bounds, finiteness remains conditional on wide, unbounded inputs causing no overflow.
  - `tolerance`: Optional operator-wide `ErrorTolerance` (`abs_tol`, `rel_tol`, and `scale`: `exact` or `magnitude`, with per-output override via `OpSpec::effective_tolerance`).
- `math`: Closed 14-primitive compositional pure-tensor DAG (`TensorNode`) validated via single-source `OpSpec::infer_shapes`, evaluated in FP64 by `eval_op_spec` (with lockstep cancellation-free term magnitudes via `eval_op_spec_with_magnitude` -> `EvalOutputWithMagnitude`, where epilogue `CastBf16`/`CastF16`/`CastF32` preserves `mag_x.max(v.abs())`, and to exact packed output bytes by `eval_op_spec_encoded`), and verified symbolically by `verify::functional`:
  - `pointwise`: `func` (`add`, `sub`, `mul`, `div`, `floor_div`, `mod`, `neg`, `abs`, `sqrt`, `rsqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `sigmoid`, `silu`, `gelu`, `max`, `min`, `where`, `cmp_eq`, `cmp_lt`, `cmp_le`, `cast_bf16`, `cast_f16`, `cast_f32`, `softcap`, `scale`), `inputs`, optional `const_f64`.
  - `reduce`: `kind` (`sum`, `max`, `min`, `abs_max`, `mean_sq`), `input`, optional `axis` / `keepdims`, optional `eps`.
  - `contract`: N-D/batched or indirect-indexed matrix product `out = lhs @ rhs` (or `lhs @ rhs^T` when `transpose_rhs: true`, with optional `lhs_index` / `rhs_index`).
  - `dequant`: N-D block-scaled dequantization (`format`: `nvfp4_ue4m3_b16` or `mxfp8_ue8m0_b32`, `codes`, `scales`, optional `tensor_scale`), composable into `contract` or pointwise graphs.
  - `quantize`: Multi-output block-scaled quantization (`out_codes`, `out_scales`, optional `out_tensor_scale`, `input`, `format`) with exact IEEE-754 bit-math `ue8m0` / `ue4m3` scale rounding and packed-byte evaluation.
  - `reshape`: Volume-preserving N-D view reshaping (`out`, `input`, `shape`).
  - `transpose`: N-D axis permutation (`out`, `input`, `perm`).
  - `slice`: N-D contiguous axis slice (`out`, `input`, `axis`, `start`, `end`).
  - `concat`: N-D concatenation along `axis` (`out`, `inputs`, `axis`).
  - `gather`: N-D indexed lookup (`out`, `table`, `indices`, optional `axis`, `batch_dims`).
  - `scatter`: N-D indexed update (`out`, `base`, `indices`, `values`, `mode`: `write` or `add`, optional `axis`, `batch_dims`, `null_index`).
  - `topk`: Multi-output top-k selection (`out_values`, `out_indices`, `input`, `k`, `axis`, `largest`).
  - `attention`: 2D/3D/4D scaled dot-product / GQA / paged attention (`out`, optional `out_lse`, `q`, `k`, `v`, `scale`, `causal`, optional `swa_window`, `score_softcap`, `page_table`, `kv_lens`, `score_bias`, `sinks`, `varlen_cu_seqlens`).
  - `causal_conv1d`: Stateful 1D causal convolution (`out`, `state_inout`, `input`, `weight`, `slot_ids`, `positions`, `window`, `scale`, `null_slot_id`).

## Mathematical `OpSpec` Fusion (`verikernel::spec::fuse_op_specs` & `verikernel fuse-spec`)

Multi-stage fused operator contracts are derived mechanically from trusted component `OpSpec`s rather than hand-authored by an untrusted optimizer:

- **Layer 1 — Pure `OpSpec` Mathematical Composition (`verikernel/verifier/src/spec/fuse.rs`)**:
  - `fuse_op_specs(&SpecFusionRequest) -> Result<SpecFusionResult, FusionError>` composes an ordered sequence of validated component `OpSpec` stages bound by logical parameter names and explicit `live_outputs`, collecting all structural, dimensional, aliasing, and precondition errors in one pass.
  - **Dimension Unification**: Union-Find unifies symbolic dimensions across shared logical buffers, bound dim scalars, and optional `dim_aliases`, intersecting `DimBound`s (`max(min)`, `min(max)`, `lcm(multiple_of)`, exact `eq`) and rewriting all `ShapeDimExpr` strings in buffer shapes, `Reshape`, `Slice`, and `TopK`.
  - **Mathematical Cast-Elision Semantics (`CastElisionPolicy::Mathematical`)**: For `ExactAlgebraic` producer stages ending in a trailing storage-epilogue cast (`CastBf16` / `CastF16` / `CastF32` matching the producer output buffer's storage dtype), internal downstream consumers wire directly to the pre-cast mathematical SSA value while externally live outputs retain their root `Cast*` at `depth == 0` (keeping `discontinuous_spec == false` for quantitative `ErrorTolerance` certification). Dead intermediate casts are pruned by reverse reachability from `live_outputs`; explicit `Quantize`/`Dequant` primitives and `ExactBitwise` stages are never silently stripped (`CastElisionPolicy::Preserve` retains all casts verbatim).
  - **Preconditions, `InOut` & Tolerances**: External inputs intersect `value_range`, OR-combine `null_slot_protected`, and combine `elem_invariant` (failing closed if a consumer demands `elem_invariant` on a computed intermediate). Repeated `in_out` updates SSA-rename intermediate writes and bind only the final write to the external buffer name; dead `in_out` buffers demote cleanly to `in` (except `CausalConv1d.state_inout`, which must remain live). Each surviving float/quant output inherits its producing stage's `effective_tolerance` (or an explicit `output_tolerances` override), never silently loosening bounds.
  - **Differential Equivalence Oracle**: `check_fusion_eval_equivalence` verifies exact `f64` agreement between sequential stage evaluation and `eval_op_spec(&fused_spec)` on concrete inputs.
- **Layer 2 — `StepGraph` / `FusePattern` Integration (`verikernel/cli/src/fusion.rs`)**:
  - `verikernel fuse-spec` supports both standalone Layer 1 manifests (`--request`) and verified `makos` `StepGraph` subgraphs (`--graph`, `--program`, `--ops`, `--specs`, `--fused-op`, `--out-spec`, `--out-plan`).
  - Validates every component `OpSpec` against its `StepGraph` `OpDecl` signature and call-site `VarDecl` bounds, computes whole-program buffer liveness via `makos_step::ScheduleAnalysis` (eliminating only dead `BufferKind::Workspace` buffers while preserving `Io`, `Carry`, `State`, exported, and downstream-read buffers), checks topological/liveness parity across all matched occurrences when `all_occurrences == true`, and emits a tamper-evident `FusionPlan` carrying canonical SHA-256 digests of the derived fused `OpSpec` and every component `OpSpec`.
  - `verikernel compile --fusion-plan <plan.json> --out-fuse-pattern <fp.json> --out-recipe <recipe.json>` verifies the canonical `OpSpec` SHA-256 against `FusionPlan` before Dual-SMT verification and 0-spill `.cubin` compilation, then atomically emits an ABI-aligned `makos_opt::FusePatternSpec` / `OptRecipe` ready for `makos_opt::compile_recipe`.

## VeriGraph partitioning

One immutable `OpSpec` defines the mathematical function. A kernel author chooses a cut
and supplies two implementations. `verikernel::graph::partition_after` derives the two
stage interfaces from the existing tensor DAG. It borrows the source for the lifetime
of the checked `Partition`. The operation preserves the source parameter order at the
Makos boundary.

```rust
use std::collections::BTreeMap;
use verikernel::graph::partition_after;
use verikernel::spec::{OpSpec, ParamSpec, SpecError};

fn inspect(source: &OpSpec) -> Result<(), SpecError> {
    let cut = partition_after(source, "inv_rms", &BTreeMap::new())?;
    let names = cut.intermediates().map(ParamSpec::name).collect::<Vec<_>>();
    assert_eq!(names, ["h", "inv_rms"]);
    let [producer, consumer] = cut.stages();
    assert_eq!(producer.math.len() + consumer.math.len(), source.math.len());
    Ok(())
}
```

### What the cut establishes

The cut follows the named producer in the given topological order. Each stage keeps
an unchanged slice of `math`, including every explicit cast. Private prefix results
used in the suffix become local buffers in definition order. A public result
produced before the cut retains its original storage. Its producer writes the
external buffer and subsequent stages can read it. Each stage retains the
scalar parameters it reads and the dimension bindings needed by its tensors.

This is the same definition/use rule used by
[PyTorch FX `split_module`](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/fx/passes/split_module.py#L206-L250).
The existing `OpSpec` supplies the node order, operands and symbolic dimensions.
Makos handles dimension substitution, workspace planning and graph replacement.

For [residual addition and RMSNorm](../corpus/flagship/residual_rmsnorm_bf16/spec.json),
the cut determines which values need storage.

| Cut after | Intermediate tensors | Reason |
|---|---|---|
| `h` | `h[rows, 32]` | The consumer computes the statistic and normalization. |
| [`inv_rms`](../../templates/kernel/partition/request_inv_rms.json) | `h[rows, 32]`, `inv_rms[rows, 1]` | The normalization still needs the residual sum. |
| `scaled` | `scaled[rows, 32]` | The final BF16 cast remains in the consumer. |

A row statistic from an implicit last-axis reduction normally carries a row-broadcast
flag. A conventional rank-one buffer instead aligns to the last axis. The extra unit
dimension preserves the row index across storage. The checker compares symbolic
operand coordinates using the PTX specification lowerer's broadcast rules and checks
that reduction domains stay fixed. This catches row/column swaps even at `rows = 32`.
The argument for composition is local to each node. Its operation and operands stay
fixed, and each output coordinate reads the same input coordinates as in the source.

In the [branched example](../../templates/kernel/partition/residual_branch.spec.json),
cutting after `y` leaves only `h` private. The consumer reads both `h` and the
external output `y` to compute `z = h + y`. Cutting the resulting producer again
after `h` allocates no additional local. The caller already supplies its storage.

The cut supports pure `exact_algebraic` graphs with pointwise operations,
reductions, dense contractions and dense attention. Buffers use FP32, FP16 or
BF16. Each dimension has at most one scalar binding. At least one value must
cross the cut and the suffix must produce an external output. Mutable buffers,
bitwise contracts and unsupported operations cause a diagnostic. Finding a
profitable cut and generating PTX remain separate tasks.

### Compile and replay

Run [the CLI example](../README.md#verigraph-partitioning) with the
[request](../../templates/kernel/partition/request.json) below. All file paths in
the request resolve relative to its directory. The optional `storage` object maps
private crossing tensor names to `f32` (default), `f16` or `bf16`. The
[BF16 variant](../../templates/kernel/partition/request_bf16.json) pairs its storage
choice with matching loads and stores.

```json
{
  "after": "h",
  "stages": [
    {"ptx": "residual_add_f32.ptx", "launch": "residual_add.launch.json"},
    {"ptx": "rmsnorm_f32.ptx", "launch": "rmsnorm.launch.json"}
  ]
}
```

Both launches must target the same SM and run sequentially on one GPU without
PDL or tensor maps. The CLI verifies each PTX entry against its derived spec under
Z3 and CVC5 across all five domains. It assembles the verified bytes, enforces the
usual spill, stack and shared-memory checks, and binds the resolved PTX parameter
order to external parameters and local buffers. It checks the emitted resource
IDs against the original argument names. The final `OpPatch` uses one logical call
with two launches. Makos plans the storage for `OpPatch.locals`.

An optional `"graph": "baseline.json"` asks the compiler to check the existing
`StepGraph` and every call to the source op. The graph must provide matching
parameter names, order, access and types. Buffer arguments must be full, zero-offset
buffers with matching shape expressions after dimension substitution. State,
peer and multicast views, aliased outputs, constrained scalar constants and
unproved dynamic divisibility are rejected. The CLI applies the patch with
`makos_opt::apply_patch`, including static and graph-swap verification. Without
a graph, checking the intended call sites remains the caller's responsibility.
The source math and its input preconditions are supplied by the author. The compiler
makes no claim about the implementation being replaced.

Choose a new `--out-dir`. The compiler publishes the directory by one rename after
all requested checks succeed. It contains the following files.

| Files | Contents |
|---|---|
| `source.spec.json`, `request.json` | Original source and a replay request using local paths |
| `producer.*`, `consumer.*` | PTX, launch binding, derived spec, cubin and sibling `.cubin.vkcert.json` with hashes |
| `candidate.json` | The Makos candidate with final module paths and a reproduction command |
| `baseline.json`, `graph.json` | Input and patched StepGraphs when a graph was supplied |

To replay in a fresh directory, pass the saved `source.spec.json` as `--spec` and
the saved `request.json` as `--partition`. The compiler derives the stage specs
and wiring again. Keep the generated candidate with its modules at the published
paths. Rebuild it if the directory moves.

### Numerical guarantee

Storage dtype describes a physical boundary. The numerical verifier checks half-precision
register formats at conversions, scalar and packed arithmetic, and global stores even with `require_finite = false`.
A BF16 producer paired with an FP16 decoder would reinterpret the stored bits.
FP32 and BF16 materializations implement
the same ideal DAG under this policy and can produce different output bits. A pass
establishes the checked structural relation and the two per-kernel verification
results. The graph checker runs in ordinary Rust. Only the existing VeriKernel core
has a Verus proof. Simulator comparisons are regression tests on concrete inputs.

The compiler keeps each `numerics.tolerance` or output `tolerance` on the original
source. For a bounded source, `Partition::verify_producer` can attach a proved range
to each consumer input. The numerical replay propagates both actual intervals and
errors through the intermediate stores. If a requested bound remains unproved the
CLI returns `INCONCLUSIVE` (exit 2, `PartitionToleranceUnproved`) and publishes no
candidate. A malformed cut or a failed kernel check returns `FAIL` (exit 1).

Use [model verification](model-verification.md) to validate the complete delivered
Step program against an independent source. A locally correct split does not
establish that a caller passed the intended residual, slot index or weight.

## Optimizer-Owned Launch Binding (`LaunchBinding`)

A `LaunchBinding` JSON document binds a `.ptx` implementation to an `OpSpec`:

- `entry`: `.visible .entry` symbol name in `.ptx`.
- `target_sm`: `"sm_90"`, `"sm_90a"`, `"sm_120"`, or `"sm_120a"`.
- `cuda_minor_version`: Target CUDA minor version (e.g., for CUDA version-gated cache hints).
- `block`: 3D CTA thread dimensions (`[bx, by, bz]`).
- `grid`: 3D grid expressions (`[gx, gy, gz]`, positive integers or symbolic `dims`).
- `static_smem_bytes`, `dynamic_smem_bytes`, `max_smem_limit`: Declared shared-memory budgets verified against `.shared` declarations and `ptxas -v` output.
- `cluster_ctas`, `non_portable_cluster_optin`: Multi-CTA DSMEM cluster geometry (`2` for 2-CTA clusters).
- `pdl`, `pdl_dependent`: Programmatic Dependent Launch enablement and the list of global input parameters that must be dominated by `griddepcontrol.wait`.
- `arg_map`: Optional positional mapping from PTX `.entry` parameters to `OpSpec.params` names, `tensor_maps` keys, `multi_gpu` parameter names, or `"zero"`. When empty, PTX parameter names bind directly to `OpSpec.params`, `tensor_maps`, or `multi_gpu` names via `verikernel::ptx::resolve_entry_params`.
- `tensor_maps`: Optional `BTreeMap<String, TensorMapBinding>` binding 128-byte `.param .align 64 .b8 <name>[128]` `CUtensorMap` descriptors to an `OpSpec` buffer parameter. Each `TensorMapBinding` declares `buffer`, innermost-first `box_dims` (1D–5D), optional `elem_strides`, `swizzle` (`none`, `b32`, `b64`, `b128`), `interleave` (`none` required; interleaved layouts fail closed during validation), and `oob_fill` (`zero`, `nan_request_zero_fma`). Translated by `verikernel-cli` into `makos_step::KernelArg::TensorMap(TensorMapDecl)`.
- `multi_gpu`: Optional `MultiGpuBinding` for SPMD multi-GPU device-side collective kernels (`OpSpec` models the collective over a leading `world_size` dimension on symmetric buffers without adding new `OpSpec.math` primitives):
  - `world_size_dim`: Name of the `OpSpec.dims` symbol giving the communicator rank count `W >= 2`.
  - `rank_param`: PTX `.param .u32` carrying the caller's rank (`0 <= rank < W`, bound to `VarUniformity::Rank`).
  - `buffer_views`: `BTreeMap<String, SymmetricBufferView>` mapping PTX pointer parameters to `LocalSlice { buffer }` (rank-local slice `buf[rank, ...]`), `PeerTable { buffer }` (`u64[W]` symmetric peer-pointer table for NVLink/PCIe P2P), or `Multicast { buffer }` (`sm_90a` `cuMulticast*` NVSwitch virtual address). `PeerTable` and `Multicast` cannot be mixed in one kernel; in `verikernel-cli::makos_adapter`, `ParamIdx(0..spec.params.len())` always stay logical unicast buffers while `PeerTable` and `Multicast` each append a dedicated auxiliary `OpParam`.
  - `sync_channels`: At most 1 `.sys` cross-rank barrier channel (`SyncChannelDecl { max_ctas, epoch_param, kind }`) of kind `PeerMailbox { peer_table_param, local_buf_param }` or `MulticastCounter { mc_param, local_buf_param }` (with `local_buf_param` mapped to `Access::InOut` in `makos_adapter`).
  - `extern_transports`: Optional `BTreeMap<String, ExternTransportDecl>` declaring abstract vendor-neutral RDC `.extern .func` inter-node NIC transport boundaries (`Put` / `QuietSys`) verified at the contract/memory/sync layer without encoding vendor NIC hardware semantics in PTX.

## Canonical Hopper (`sm_90a`) & Blackwell (`sm_120a`) PTX Subset

`verikernel` targets the performance-critical Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`) PTX 8.7 subset (including compiler-emitted `nvcc -O3` constructs):

- **Module Structure & Control Flow**:
  - `.func` helper DAGs (inlined during normalization; recursion, indirect calls, and volatile physical `%warpid`/`%nwarpid` fail closed), multi-token `.target`, `.pragma`, `.file`/`.loc`, `.section .debug_*`, `.explicitcluster`, `.reqnctapercluster`, nested `{ ... }` lexical scopes, `.extern .shared` dynamic arenas, initialized `.const`/`.global` LUTs, `.maxntid`/`.reqntid`/`.minnctapersm`/`.maxnreg`, and both pre-tested (`while`) and bottom-tested (`do-while`) counted loops (including single-trip-counter coupled loop IVs).
- **Tensor Core MMA & Warpgroup `wgmma`**:
  - `mma.sync.aligned.m16n8k16.row.col.{f32,f16}.{bf16,f16}.{bf16,f16}.{f32,f16}` and `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32`
  - Hopper (`sm_90a`): `wgmma.fence.sync.aligned`, `wgmma.mma_async.sync.aligned.m64nNk{16,32}.{f32,f16}.{bf16,f16,e4m3,e5m2}.{bf16,f16,e4m3,e5m2}` (SS and RS modes with swizzled `Xor32B`/`Xor64B`/`Xor128B` GMMA descriptors), `wgmma.commit_group.sync.aligned`, `wgmma.wait_group.sync.aligned`
  - Blackwell (`sm_120a`): `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` and `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
- **TMA, Shared-Memory Matrix & Async Staging**:
  - `cp.async.bulk.tensor.{1..5}d.shared::cta.global.tile.mbarrier::complete_tx::bytes` (G2S, requiring `cvta.param.u64` on `.param` `CUtensorMap`), Hopper `.shared::cluster...multicast::cluster` G2S (rejected on `sm_120`), and `cp.async.bulk.tensor.{1..5}d.global.shared::cta.tile.bulk_group` (S2G) with `Swizzle<B,4,3>` (`none`, `b32`, `b64`, `b128`); `sm_100a`-only `.cta_group::*` modifiers are explicitly rejected.
  - `fence.proxy.async.shared::cta`, `cp.async.bulk.commit_group`, `cp.async.bulk.wait_group`, `cp.async.bulk.wait_group.read`
  - `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16` and `stmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16` (supporting `Linear`, `Pad16B`, `Xor32B`, `Xor64B`, and `Xor128B` shared-memory layouts)
  - `cp.async.{ca,cg}.shared.global` (3- and 4-operand `src-size` zero-fill forms across `2..=4`-stage ring buffers), `cp.async.commit_group`, `cp.async.wait_group`
- **Commutative Atomics & Reductions**:
  - `atom[.<sem>.<scope>].{global,shared}.{add,min,max,and,or,xor}.<dtype>` and `red[.<sem>.<scope>].global.{add,min,max,and,or,xor}.<dtype>` (same-scope commutative updates permitted; mixed atomic/non-atomic, cross-scope, and low-precision floating-point atomics rejected).
- **Cluster DSMEM, Warp Specialization & Barriers**:
  - `bar.sync`, Hopper named warpgroup barriers (`bar.arrive id, count`, `bar.sync id, count`), `setmaxnreg.{inc,dec}.sync.aligned.u32`, `barrier.cluster.arrive`, `barrier.cluster.wait`, `fence.mbarrier_init.release.cluster`
  - `mbarrier.init.shared::cta.b64`, `mbarrier.arrive[.expect_tx].shared::cta.b64`, `mbarrier.try_wait.parity.shared::cta.b64` (including multi-warpgroup looped dynamic N-stage producer/consumer rings with `ToggleInverted` initial phase and sibling consumer arrival summation)
  - `mapa.shared::cluster.u32`, `mapa.u64` (generic cluster shared addressing), `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`
- **ITS Warp, Multi-GPU NVLink/NVSwitch Collectives & PDL Primitives**:
  - `shfl.sync.{bfly,down,idx}.b32` with exact active lane mask (`0xffffffff` or verified sub-warp mask), `bar.warp.sync`, `vote.sync`, `discard.global.L2`
  - `elect.sync` (verified single-lane uniqueness)
  - Hopper `sm_90a` NVSwitch multicast (`multimem.ld_reduce.relaxed.sys.global.add.{f32,acc::f32.v4.bf16x2}`, typed `multimem.st.relaxed.sys.global.v4.{f32,bf16x2}`, `multimem.red.release.sys.global.add.u32`; rejected on `sm_120`/`sm_120a`)
  - Cross-rank `.sys` memory ordering and epoch barriers (`ld.acquire.<scope>.global.u32`, `st.release.<scope>.global.u32`, `fence.acq_rel.<scope>`, `fence.proxy.alias` in CTA-uniform post-barrier context, modular wraparound-safe `(val - target) < 0` spin-acquire loops) and abstract vendor-neutral RDC `.extern .func` inter-node transport boundaries (`Put` / `QuietSys`)
  - `griddepcontrol.wait`, `griddepcontrol.launch_dependents`

## Five Verification Domains

| Domain | Guarantees Checked | Failure Output |
|---|---|---|
| `contract` | Target SM (`sm_90`/`sm_90a`/`sm_120`/`sm_120a`, enforcing strict cross-arch isolation and rejecting `sm_100a`-only `.cta_group::*`, `multimem.*` on `sm_120`, and volatile `%warpid`/`%nwarpid`), `.entry` ABI resolution, bit-widths, `TensorMapBinding` descriptors (`interleave == none`), `MultiGpuBinding` (`world_size >= 2`, `sync_channels.len() <= 1`, unicast `PeerTable` vs `Multicast` mutual exclusion), unique buffer IDs (`DuplicateBufferId`) & Verus-checked writable parameter non-aliasing (`WritableBufferAlias`), grid/block/cluster validity, static & dynamic SMEM limits, PDL configuration | Line-attributed contract error |
| `memory` | Unified N-D global & shared bounds (`GlobalInBounds` including load-site `AuxTableLoad` on peer-table/epoch pointers and cross-rank peer rank bounds, `SharedInBounds`), alignment, 64-bit address taint freedom & 32-bit step/offset non-wraparound (`Int32AddressOverflow`, N-D Horner `U32OffsetNoOverflow`), `cvta.param.u64` TMA handle conversion & 16B shared alignment (`TmaAligned`), GMMA swizzled descriptor validation (rejecting flat `> 16B` `NoSwizzle`), unified N-D grid-wide and cross-rank global WAW/RAW/WAR DRF (`GlobalAccessDisjoint` with commutative atomic scope checks, multi-CTA sync-channel `cta_coord` injectivity, & fail-closed `IncompatibleGlobalView`), null-slot & OOB-slot suppression, footprint-driven pairwise shared access disjointness (`SharedAccessDisjoint` across static and sliced `extern .shared` arenas with physical XOR swizzle), byte-accurate shared must-initialization (`SharedReadInitialized` via constructive Euclidean `QF_LIA` witnesses / Presburger `LIA` fallback, plus `SharedMemoryUninitializedRead`), cluster rank bounds and multicast masks (`ClusterRankInBounds`: `0 <= dest_rank < cluster_ctas`) | Concrete `(ctaid, tid, dim, read_byte)` SMT witness |
| `sync` | Uniform CTA barriers, named warpgroup barrier participant counts (`bar.{arrive,sync} id, count` validated against exact warpgroup/warp active-thread partitions, preserving CTA-wide race footprints across partial barriers), cross-rank `.sys` epoch barriers (`PeerMailbox` warp-parallel/elected with exact `lane_var_id` binding & `MulticastCounter`, transitive `cta_coord` equality across `EpochLoad -> Arrive -> Wait -> StepEpochCommit`, pre/post CTA `bar.sync`, CTA-uniform post-barrier `fence.proxy.alias`, wraparound-safe monotonic epoch progression, and exit barrier/quietness before `Return` for NVLink/NVSwitch/NIC remote writes), `wgmma.{fence,commit_group,wait_group}` pipeline discipline (requiring fresh `wgmma.fence` after shared-memory or wait transitions and rejecting premature `mbarrier.arrive` before draining in-flight `wgmma` reads via `MbarrierArriveBeforeWgmmaWait`), `setmaxnreg` warpgroup uniformity and action consistency, `2..=4`-stage `cp.async` and `cp.async.bulk` (`bulk_group` / `bulk_group.read`) stage protection, mandatory `fence.proxy.async.shared::cta` visibility before TMA S2G reads, static & multi-warpgroup looped dynamic N-stage `mbarrier` single-lane init + exact arrival-count and TX-byte parity across arbitrary `K`-arm warpgroup partitions, cross-CTA `dest_rank == mbar_dest_rank`, `While` & `DoWhile` loop termination and integer non-wraparound (`LoopTerminates` / `LoopTerminationUnproved`), ITS exact-mask shuffles, PDL wait dominance | Concrete `(trip, thread, phase)` violation witness |
| `functional` | Tag-free N-D `TensorExpr` (`TensorExpr::Reduce`) equivalence across all 14 `OpSpec.math` primitives (`ExactBitwise` structural + `QF_LIA`; `ExactAlgebraic` canonicalizer/`RatPoly` with `<= 2` `f32`-ULP `SpecBasis` literal enclosures + purified `QF_LIA -> QF_UFNRA` dual-SMT with concrete `f64` witness validation), multi-warp cooperative `cp.async` / `ldmatrix` / `stmatrix` / `mma` / `wgmma` lifting (enforcing exact hardware `Swizzle<B,4,3>` 128B row-atom bijection, two-consumer physical SMEM alignment, and valid `wgmma` scaling/SBO descriptors), multi-warpgroup looped TMA ring streams, unit-stride lane-basis & 2-level CTA reductions, `ClusterSlotMap` cross-CTA routing, slice-aware shared-memory & TMA G2S/S2G/multicast lifting, `TopK`, quantization, commutative `InOut` `AtomicAdd`, constructive pure-`QF_LIA` N-D output coverage (including reversed-grid LPT `rev_ctaid.{x,y,z}`, guarded Euclidean `div_mod_const_guarded` constant-stride splitting, mixed-radix `SiteShift` multi-site unrolled stores, and multi-site `TmaStore`), N-D `ArrayReadOrigin` indirect scatter/gather, unified single-step/unrolled/peeled and row-isolated multi-pair MMA/WGMMA FlashAttention `QF_UFNRA` recurrence proofs + live intra-tile causal/SWA/LSE proofs, and syntactic cancellation-free magnitude non-inflation (`M(actual) <= M(expected)`) + `root_cast_dtype` / `discontinuous_spec` inspection (`VerifiedOutputEquiv`) | Pinpointed mismatch or uncovered output coordinate |
| `numerics` | Flow-sensitive RPO CFG outward-rounded dyadic interval, finiteness, and quantitative `ErrorEnvelope` analysis (`RegVal::{Scalar, Packed, Unknown}`, dual `intrinsic` vs `overflow` `FloatInterval`, input `.ftz` flushing `apply_input_ftz`, sticky `inexact_control` & `inexact_preds` branch-flip guarding, `BlockState::smem` gated on Verus `verified_smem_regions`, wraparound-sound `IntRange`, `SqLowerBound`/`RsqrtSqBound` RMSNorm clamping, exact small-trip loop unrolling & must-execute closed-form recurrences, coupled online-softmax / FlashAttention score-accumulation & quotient bounds in `softmax.rs`), architecture-dispatched Hopper (`QGMMA` FP22 + FTZ / `2xHMMA+FADD` warp FP8 / `HMMA`) and Blackwell (`BFMA`) step errors, positive denominators (`rsqrt`/`sqrt`/`rcp`/`div`/`lg2`/`sin`/`cos`), minimum accumulator width, `cvt` type & integer-rounding fidelity, `max.NaN` and low-precision float atomic rejection, `NonFiniteOutputStore` certification, and exact 3-point concave piecewise-linear `ErrorTolerance` certification (`ToleranceScale::Exact` / `Magnitude` with `against_rounded_spec` root-cast composition and fail-closed `ToleranceRequiresFunctionalDomain` / `ToleranceUnverifiedDueToFunctional` / `ToleranceUnsupportedDiscontinuousSpec` / `ErrorToleranceExceeded` diagnostics) | Line-attributed numerical hazard or quantitative tolerance bound diagnostic |

## Silicon Calibration & Flagship Parity

- **Production-Scale SOTA Flagship Silicon Validation (`tests/sota_flagship_kernels.rs`, `corpus/sota_{sm90a,sm120a}/`, `tests/data/{sm90a,sm120}_sota_hw_report.json`, `scripts/sota_flagship_bench.py`)**: All 10 production-scale kernels (`5` Hopper `sm_90a` on NVIDIA H20 + `5` Blackwell `sm_120a` on NVIDIA RTX PRO 6000 Blackwell) pass 5-domain Dual-SMT verification (`Z3 ∧ CVC5`), full CPU simulator parity, `0`-spill `ptxas -O3` compilation within hardware register and SMEM launch ceilings, and live silicon interleaved A-B/B-A benchmarking at **`0.983x–1.096x`** against autotuned `cuBLASLt` (BF16/FP8/NVFP4/grouped MoE), `PyTorch SDPA` (causal GQA FlashAttention), and `nvcc -O3` (slot-indexed Gated Delta Rule with null-slot-0 immutability and full state parity). Every checked-in `kernel.ptx` SHA-256 digest, `parity_ok`, and `sota_ratio >= 0.95` is re-verified in offline CPU CI.

- **Production-Scale Multi-GPU `8×H20` (`NV18` NVSwitch) Collective Validation (`tests/sota_multigpu_kernels.rs`, `corpus/sota_multigpu_sm90a/`, `tests/data/sm90a_multigpu_sota_hw_report.json`, `scripts/sota_multigpu_nccl_runner.cu`, `scripts/sota_multigpu_bench.py`)**: All 4 production-scale device-side collectives (`nvls_allreduce_bf16_multimem` 32 MiB NVSwitch multicast, `p2p_allreduce_bf16_oneshot` 64 KiB P2P one-shot with `0` multicast SASS, `moe_nvlink_dispatch_bf16` with `-1` null-slot suppression, and `moe_nvlink_combine_bf16`) pass 5-domain Dual-SMT verification (`Z3 ∧ CVC5`), lockstep multi-rank CPU simulator parity, `0`-spill `ptxas -O3 -arch=sm_90a` compilation (`21–40` regs), and live `8×H20` (`NV18`) interleaved A-B/B-A benchmarking at **`1.1894x–1.4051x`** `NCCL 2.28.3` with `0.0` max error, 1,000-step host-free `cudaGraphLaunch` replay, and `0xFFFFFFF8u` `u32` rollover verification (`sm90a_multigpu_sota_hw_report.json` SHA-256-locked in offline CPU CI).

- **NVIDIA H20 Hopper (`sm_90a`) calibration (`tests/sm90a_silicon_calibration.rs`, `tests/data/sm90a_silicon_vectors.json`, `scripts/sm90a_silicon_calibrate.py`)**: 40 `sm_90a` PTX modules (`51` entries, `0` spills) executed on live NVIDIA H20 silicon (`CC 9.0`, driver `13000`) covering all 7 Hopper Tensor Core families (`bf16_f32`, `f16_f32`, `f16_f16`, and all 4 `fp8` `{e4m3,e5m2}x{e4m3,e5m2}` pairs) across `mma.sync`, `wgmma` SS/RS, and 4-step `multi_k` chains (`8,116` total outputs at **0 bit mismatches** and **0 outward error-bound violations**), `640` bit-exact `e5m2` conversions (`cvt.rn.satfinite.e5m2x2.f32` -> `0x7f` NaN, `cvt.rn.f16x2.e5m2x2` -> `0x7fff` NaN), `8` E2E TMA/`wgmma`/`stmatrix`/multicast/warp-specialized kernels plus `2` `NoSwizzle` flat/core-matrix probes matching `simulate_grid*` byte-for-byte, and all `11` H20 SFU accuracy sweeps strictly contained in `hw_numerics::sfu_envelope`.

- **Micro-kernel & HPEC Tensor Core calibration (`tests/silicon_calibration.rs`, `tests/data/sm120_silicon_vectors.json`)**: 23 standalone `sm_120a` micro-kernels — covering asymmetric MMA layouts, `ldmatrix`, sub-warp shuffles, `cp.async`, and 512 High-Precision Error Characterization (HPEC) BFMA probes across `BF16` (`neab = 2`, 26-bit aligned accumulator, RZ), `F16 -> F32` (`neab = 2`, RZ), `F16 -> F16` (`neab = 2`, RNE), `MXFP8` (`neab = 2`, RZ, `ue8m0` global bias), and `NVFP4` (`neab = 12`, 35-bit aligned accumulator, RZ, per-element `ue4m3` scaling) plus NaN/Inf/subnormal/signed-zero edge cases — match the pure-integer CPU simulator (`sim/mma.rs`, `sim/alu.rs`) bit-for-bit (0-ULP, 0 bit differences across all 512/512 HPEC cases and all 23/23 kernels). All 11 RTX PRO 6000 SFU accuracy sweeps (`ex2`, `lg2`, `rsqrt`, `rcp`, `sqrt`, `tanh` across normal, subnormal, and FTZ regimes) are strictly contained within `hw_numerics::sfu_envelope`.
- **Flagship silicon validation (`tests/flagship_silicon_report.rs`, `tests/data/sm120_flagship_hw_report.json`)**: All 8 flagship kernels (including 2-CTA DSMEM cluster `mapa`/`st.async`/`mbarrier`, double-buffered XOR-swizzled `cp.async` + `ldmatrix`, PDL, and stateful `in_out` null/OOB-slot suppression) execute on real RTX PRO 6000 Blackwell (`sm_120`) hardware via a uniform CUDA Driver API (`cuLaunchKernelEx`) runner against `nvcc -O3 -arch=sm_120a` baselines with alternating A-B/B-A timing. 100% of every `Out` and `InOut` buffer is verified against both `eval_op_spec` and `simulate_grid`, achieving **0-ULP bit-exact simulator-to-silicon parity** across all `F32` flagship outputs (including signed Tensor Core GEMMs `tiled_gemm_bf16`, `block_scaled_gemm_mxfp8`, `block_scaled_gemm_nvfp4`, and `causal_conv1d_pdl`) and `bf16_ulp_dist <= 1` on SFU-heavy BF16 kernels (`residual_rmsnorm_bf16`, `online_softmax_swa_attn_bf16`).
- **Quantitative `ErrorTolerance` silicon validation (`tests/silicon_error_bounds.rs`, `corpus/hw_calibration/sm120_error_bounds_calibration.json`, `scripts/sm120_error_bounds_hw.py`)**: All 19 certified `ErrorTolerance` kernels (20 certified outputs covering BF16 cancellation MMA, F16 deep-subnormal `Exact` & `Magnitude` MMA, MXFP8 block-scaled MMA, NVFP4 `ue4m3`+`tensor_scale` MMA, `D=32`/`D=256` RMSNorm, wide-domain `[-1000, 1000]` SwiGLU, GeLU-tanh, RoPE `.ftz`, `window=4` Causal Conv1D + SiLU, PDL Causal Conv1D, 8-CTA Split-K `red.global.add.f32`, Online Softmax SWA BF16, 2-warp MMA FlashAttention-2 `out` + `lse`, and all 4 adversarial corpus blue tolerance kernels) compile with `0` spills under `ptxas -O3 -arch=sm_120a` and execute **256 adversarial + stratified random trials per kernel (`4,864` launches / `2,056,192` output elements)** on RTX PRO 6000 Blackwell (`sm_120`, driver `13020`) with **`0` tolerance violations**, `0`-ULP bit-exact simulator-to-silicon parity across all 7 pure MMA/FMA kernels and both `state_inout` buffers (`1,073,152` elements), and SHA-256-pinned offline CPU replay gated in `just check verikernel-dual`.
