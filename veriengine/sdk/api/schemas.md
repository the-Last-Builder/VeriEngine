<!-- AUTO-GENERATED WIRE SCHEMA REFERENCE — DO NOT EDIT MANUALLY. -->
<!-- Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON. -->

# VeriEngine Wire Schemas (Kernel & Step-Graph Agent Reference)

Authoritative compiler-verified JSON/TOML schemas for `OpCandidate`, `OpPatch`,
`OptRecipe`, `GraphPass`, and `ProfileManifest`, together with the exact
`#[serde(...)]` wire attributes extracted from `veriengine-opt` and `veriengine-step`.

See [INDEX.md](INDEX.md) for all role-scoped API headers and [model.rs](model.rs)
for the Rust `veriengine::step` builder surface.

## 1. OpCandidate & OpPatch JSON Schema

Single-op kernel candidate payload consumed by `veriengine sandbox --candidate`, `veriengine bench --candidate`, `veriengine verify --candidate`, and `OptRecipe` patch passes.

```rust
/// Standalone target-bound [`OpPatch`] artifact (for example, `candidate.json` passed to CLI
/// verification, sandboxing, diffing, or in-situ benchmarking).
pub struct OpCandidate {
    pub op: String,
    #[serde(flatten)]
    pub patch: OpPatch,
}

/// Self-contained operator implementation replacement package.
pub struct OpPatch {
    pub provenance: PatchProvenance,
    pub modules: Vec<ModuleDecl>,
    #[serde(default)]
    pub locals: Vec<LocalTempDecl>,
    pub launches: Vec<LaunchSpec>,
}

/// Reproducibility metadata attached to an [`OpPatch`].
pub struct PatchProvenance {
    pub target_sm: String,
    pub repro_cmd: String,
}
```

## 2. OptRecipe & GraphPass TOML/JSON Schema

Declarative graph-level optimization recipe (`recipes/*.toml` or `.json`) compiled by `veriengine verify --recipe` and referenced from `ProfileManifest`.

```rust
/// Declarative optimization recipe compiled over a base [`StepGraph`].
pub struct OptRecipe {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub passes: Vec<GraphPass>,
}

/// Single composable `StepGraph` optimization pass.
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphPass {
    /// Replaces an existing op's implementation (`locals` + `launches`) without touching call sites.
    ReplaceOp {
        op: String,
        #[serde(flatten)]
        source: PatchSource,
    },
    /// Tiles an existing op over disjoint inclusive `when` intervals on `dim_param`.
    TileOp {
        op: String,
        dim_param: String,
        tiles: Vec<WhenTile>,
    },
    /// Fuses contiguous occurrences of `op_sequence` inside a `Step` program into `fused_op`.
    FusePattern(Box<FusePatternSpec>),
    /// Assigns selected calls to parallel lanes and optionally derives minimal transitive-reduced
    /// `after` dependencies automatically.
    ScheduleLanes {
        program: String,
        #[serde(default)]
        rules: Vec<LaneRule>,
        #[serde(default = "default_true")]
        auto_derive_after: bool,
    },
    /// Enables or disables Programmatic Dependent Launch (`pdl`) on matching `Step` kernel launches.
    SetPdl {
        #[serde(default)]
        op: Option<String>,
        #[serde(default)]
        launch_index: Option<usize>,
        enable: bool,
    },
}

/// Declarative source of an [`OpPatch`] inside a [`GraphPass`].
#[serde(untagged)]
pub enum PatchSource {
    /// Inline serialized [`OpPatch`].
    Inline(Box<OpPatch>),
    /// External JSON patch file resolved relative to the recipe directory.
    File {
        patch_path: String,
    },
    /// Reuses the target op's current baseline implementation (`use_baseline = true`).
    Baseline {
        use_baseline: bool,
    },
}

/// One inclusive shape tile entry for [`GraphPass::TileOp`].
pub struct WhenTile {
    pub min: u64,
    pub max: u64,
    #[serde(flatten)]
    pub source: PatchSource,
}

/// Stable call selector immune to index shifting across earlier fusion passes.
#[serde(tag = "by", rename_all = "snake_case")]
pub enum CallSelector {
    /// Selects the call with exact stable [`CallId`].
    Id {
        id: CallId,
    },
    /// Selects the `occurrence`-th (0-based) invocation of `op` in the target program.
    OpOccurrence {
        op: String,
        occurrence: usize,
    },
}

/// One lane assignment rule inside [`GraphPass::ScheduleLanes`].
pub struct LaneRule {
    #[serde(flatten)]
    pub selector: CallSelector,
    pub lane: u32,
}

/// Specification for fusing contiguous occurrences of `op_sequence` inside `program`.
pub struct FusePatternSpec {
    pub program: String,
    pub op_sequence: Vec<String>,
    pub fused_op: String,
    pub params: Vec<OpParam>,
    pub arg_bindings: BTreeMap<String, PatternArgBinding>,
    pub patch: OpPatch,
    #[serde(default = "default_true")]
    pub all_occurrences: bool,
}

/// Argument binding rule for a fused call produced by [`GraphPass::FusePattern`].
#[serde(tag = "source", rename_all = "snake_case")]
pub enum PatternArgBinding {
    /// Copies the argument bound to parameter `param` on matched call `step_offset`.
    FromCall {
        step_offset: usize,
        param: String,
    },
    /// Supplies an explicit [`CallArg`] directly.
    Literal {
        arg: CallArg,
    },
}
```

## 3. ProfileManifest (`profiles/*.toml`) Schema

Declarative deployment and verification profile manifest resolved by `veriengine verify --profile`, `veriengine logits --profile`, `veriengine bench --profile`, and `veriengine serve --profile`.

```rust
/// Complete deserialized TOML profile manifest before inheritance resolution.
#[serde(deny_unknown_fields)]
pub struct ProfileManifest {
    pub profile: ProfileHeader,
    #[serde(default)]
    pub baselines: BTreeMap<BaselineTier, BaselineSpec>,
    #[serde(default)]
    pub gates: ProfileGates,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Raw `[profile]` header table parsed from a `profiles/*.toml` manifest.
#[serde(deny_unknown_fields)]
pub struct ProfileHeader {
    pub name: String,
    pub kind: ProfileKind,
    pub package: Option<String>,
    pub inherits: Option<String>,
    pub target_sm: Option<String>,
    pub graph: Option<String>,
    pub graph_digest: Option<String>,
}

/// Role of a static profile manifest inside a model package's profile tree.
#[serde(rename_all = "snake_case")]
pub enum ProfileKind {
    /// Root anchor profile owning package identity, target SM, and frozen reference baselines.
    Reference,
    /// Candidate optimization profile inheriting directly or transitively from a `reference` root.
    Optimized,
    /// Strict bit-identical batch-invariant profile (monotonically enforces `batch_invariant = true`).
    BatchInvariant,
}

/// Raw `[baselines.<tier>]` entry requiring both a path and a pinned lowercase 64-hex SHA-256.
#[serde(deny_unknown_fields)]
pub struct BaselineSpec {
    pub path: String,
    pub sha256: String,
}

/// Closed set of frozen verification baseline tiers aligned with built-in corpus tiers.
#[serde(rename_all = "snake_case")]
pub enum BaselineTier {
    Smoke,
    Standard,
    Custom,
}

/// Raw `[gates]` verification policy overrides declared in a profile manifest.
#[serde(deny_unknown_fields)]
pub struct ProfileGates {
    pub batch_invariant: Option<bool>,
    pub kl_budget: Option<f64>,
}
```

## 4. Embedded StepGraph IR Wire Types (Referenced by `OpPatch`)

Core `veriengine::step` types serialized directly inside `OpPatch` (`modules`, `locals`, `launches`).

```rust
/// Content-addressed GPU kernel binary artifact declaration.
pub struct ModuleDecl {
    pub name: String,
    /// Lowercase 64-character hex SHA-256 content digest.
    pub sha256: String,
    /// Relative path or fetch location for loading the artifact.
    pub source: String,
    pub kind: ModuleKind,
    /// Exact target NVIDIA SM architecture (e.g., `"sm_120"`, `"sm_90a"`, `"sm_86"`).
    pub target_sm: String,
}

/// Binary format of an offline-compiled device module artifact.
pub enum ModuleKind {
    /// Raw standalone `.cubin` binary.
    Cubin,
    /// Device code extracted from an ELF `.nv_fatbin` section inside a shared object.
    NvFatbin,
}

/// Op-local temporary buffer declaration unified into the shared workspace arena during planning.
pub struct LocalTempDecl {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<DimExpr>,
}

/// One conditional or unconditional GPU action inside an `OpDecl`.
pub struct LaunchSpec {
    pub when: Option<WhenRange>,
    pub action: LaunchAction,
}

/// Typed GPU execution action eliminating invalid field combinations at compile time.
pub enum LaunchAction {
    /// Bare CUDA kernel launch from a content-addressed `.cubin` / `.nv_fatbin` module.
    Kernel {
        module: ModuleId,
        entry: String,
        grid: [DimExpr; 3],
        block: [u32; 3],
        shared_mem: DimExpr,
        cluster: Option<[u32; 3]>,
        pdl: bool,
        args: Vec<KernelArg>,
    },
    /// Row-major cuBLASLt matrix multiply `D = op(A) @ op(B)` (+ `D` when `accumulate`).
    Gemm {
        a: ResourceSlice,
        b: ResourceSlice,
        d: ResourceSlice,
        m: DimExpr,
        n: DimExpr,
        k: DimExpr,
        trans_a: bool,
        trans_b: bool,
        accumulate: bool,
        /// Optional device `F32` scalar tensor scale for FP8 operand `A`.
        #[serde(default)]
        scale_a: Option<ResourceSlice>,
        /// Optional device `F32` scalar tensor scale for FP8 operand `B`.
        #[serde(default)]
        scale_b: Option<ResourceSlice>,
        /// Enables Hopper FP8 fast accumulation (`CUBLASLT_MATMUL_DESC_FAST_ACCUM`).
        #[serde(default)]
        fast_accum: bool,
    },
    /// Cross-GPU collective communication (statically restricted to `lane == 0`).
    Collective {
        op: CollectiveOp,
        group: GroupId,
        src: ResourceSlice,
        dst: ResourceSlice,
        count: DimExpr,
    },
    /// Point-to-point send to `peer` in `group` (statically restricted to `lane == 0`).
    Send {
        group: GroupId,
        peer: u32,
        src: ResourceSlice,
        count: DimExpr,
    },
    /// Point-to-point receive from `peer` in `group` (statically restricted to `lane == 0`).
    Recv {
        group: GroupId,
        peer: u32,
        dst: ResourceSlice,
        count: DimExpr,
    },
}

/// Inclusive runtime dimension interval selecting a launch specialization (`min <= param <= max`).
pub struct WhenRange {
    /// References an op's own `ParamKind::Dim` parameter.
    pub param: ParamIdx,
    pub min: u64,
    pub max: u64,
}

/// Closed monotone unsigned arithmetic expression for buffer shapes, launch grids, shared memory,
/// byte offsets, and kernel integer dimensions.
pub enum DimExpr {
    Const(u64),
    /// References a graph-level runtime variable (valid in `StepGraph` buffers and `Program` calls).
    Var(VarId),
    /// References an op's own `ParamKind::Dim` parameter (valid only inside `OpDecl`).
    Param(ParamIdx),
    /// Load-time resolved 0-based SPMD rank index (`0..group.size`) within topology `GroupId`.
    Rank(GroupId),
    Add(Box<DimExpr>, Box<DimExpr>),
    Mul(Box<DimExpr>, Box<DimExpr>),
    CeilDiv(Box<DimExpr>, u64),
    Clamp {
        expr: Box<DimExpr>,
        start: u64,
        len: u64,
    },
}

/// Strongly typed argument passed to a bare CUDA kernel launch.
pub enum KernelArg {
    /// Device pointer to an op parameter or op-local temporary plus byte offset.
    Slice(ResourceSlice),
    /// Dynamic or constant integer scalar expression narrowed/encoded as `dtype`.
    Dim {
        expr: DimExpr,
        dtype: DType,
    },
    /// Immediate typed scalar constant (e.g., `ScalarConst::f32(...)`).
    Const(ScalarConst),
    /// Reference to an op `ParamKind::Const` parameter.
    ParamConst(ParamIdx),
    /// Byte-packed C-ABI struct.
    Pack(PackStruct),
    /// Load-time encoded 128-byte TMA descriptor.
    TensorMap(TensorMapDecl),
}

/// Strongly typed scalar constant passed to a bare CUDA kernel or op `Const` parameter.
pub enum ScalarConst {
    /// IEEE-754 `f32` stored as exact raw bits for deterministic equality and hashing.
    F32(u32),
    /// IEEE-754 `f16` stored as raw bits.
    F16(u16),
    /// `bf16` stored as raw bits.
    BF16(u16),
    I8(i8),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
}

/// Resource handle inside an `OpDecl` (either a formal parameter or an op-local temporary).
pub enum OpResource {
    Param(ParamIdx),
    Local(LocalIdx),
}

/// Byte-offset slice into an [`OpResource`].
pub struct ResourceSlice {
    pub resource: OpResource,
    pub byte_offset: DimExpr,
}

/// Declarative 128-byte TMA tensor map encoded via `cuTensorMapEncodeTiled` (at load time when
/// constant or per bucketed capture/launch when dynamic).
pub struct TensorMapDecl {
    pub base: OpResource,
    pub dtype: DType,
    /// Global tensor dimensions (innermost dimension first; rank 1..=5).
    pub dims: Vec<DimExpr>,
    /// Tile box dimensions (same rank as `dims`; each in `1..=256`).
    pub box_dims: Vec<u32>,
    /// Outer byte strides (`dims.len() - 1` entries, each 16-byte aligned).
    pub strides: Vec<DimExpr>,
    pub swizzle: SwizzleMode,
}

/// TMA swizzle pattern for `cuTensorMapEncodeTiled`.
pub enum SwizzleMode {
    None,
    B32,
    B64,
    B128,
}

/// Declarative byte-packed parameter struct for direct bare-kernel ABI binding.
pub struct PackStruct {
    pub total_bytes: u32,
    pub fields: Vec<PackField>,
}

/// Field packed at a fixed byte offset inside a C-ABI kernel parameter struct.
pub struct PackField {
    pub byte_offset: u32,
    pub width_bytes: u32,
    pub value: Box<KernelArg>,
}

/// Built-in cross-GPU collective operation executed via NCCL on `lane == 0`.
pub enum CollectiveOp {
    AllReduce,
    AllGather,
    ReduceScatter,
    AllToAll,
    /// Broadcast `count` elements from `root` to all ranks in `group`.
    Broadcast {
        root: u32,
    },
    /// Deadlock-free SPMD ring exchange: rank `r` sends `src` to `(r + delta) % W` and receives
    /// `dst` from `(r + W - delta) % W` inside one `ncclGroupStart..ncclGroupEnd`.
    RingSendRecv {
        delta: u32,
    },
}

/// Strongly typed buffer, scalar, and TMA element data types.
pub enum DType {
    F32,
    F16,
    BF16,
    FP8E4M3,
    FP8E5M2,
    FP8E8M0,
    FP4E2M1,
    I8,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

/// Typed handle referencing a `ModuleDecl` in a [`StepGraph`].
pub struct ModuleId(pub u32);

/// Typed index referencing an `OpParam` inside an `OpDecl`.
pub struct ParamIdx(pub u16);

/// Typed index referencing a `LocalTempDecl` inside an `OpDecl`.
pub struct LocalIdx(pub u16);

/// Typed handle referencing a `VarDecl` in a [`StepGraph`].
pub struct VarId(pub u32);

/// Typed handle referencing a `GroupDecl` in a [`StepGraph`].
pub struct GroupId(pub u32);
```
