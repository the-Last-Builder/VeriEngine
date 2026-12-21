// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `veriengine` (`veriengine/sdk`) — DO NOT EDIT MANUALLY.
// Role: Model Package Author (crate-root errors + `veriengine::{step, weights, model}`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Default pure-CPU features (`veriengine` in `[dependencies]`, zero CUDA).
// See `veriengine/sdk/api/INDEX.md` for all role headers and `veriengine/sdk/api/schemas.md` for wire schemas.

// --- Typed IDs, Constants & Errors ---

/// Structured diagnostic naming the offending object along with expected vs actual values.
// traits: Clone, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
pub struct Diagnostic {
    pub category: ErrorCategory,
    pub subject: String,
    pub expected: String,
    pub actual: String,
    pub message: String,
}
impl Diagnostic {
    /// Creates a structured diagnostic with explicit blame attribution.
    pub fn new(category: ErrorCategory, subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
    /// Creates a `Verify`-category diagnostic.
    pub fn verify(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
    /// Creates a `KernelArtifact`-category diagnostic.
    pub fn kernel_artifact(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
    /// Creates a `WeightArtifact`-category diagnostic.
    pub fn weight_artifact(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
    /// Creates a `CallerApi`-category diagnostic.
    pub fn caller_api(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
    /// Creates a `CudaDriver`-category diagnostic.
    pub fn cuda_driver(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
}
impl From<VerifyErrors> for Diagnostic {}

/// Explicit runtime blame categories across all `veriengine` crates.
// traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
pub enum ErrorCategory {
    Verify,
    KernelArtifact,
    WeightArtifact,
    CallerApi,
    CudaDriver,
}

/// Collection of all static diagnostics discovered in a single verification pass.
// traits: Clone, Debug, Default, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
pub struct VerifyErrors {
    pub diagnostics: Vec<Diagnostic>,
}
impl VerifyErrors {
    /// Creates an empty diagnostic collection.
    pub fn new() -> Self;
    /// Appends one diagnostic.
    pub fn push(&mut self, diag: Diagnostic);
    /// Returns `true` if no diagnostics were recorded.
    pub fn is_empty(&self) -> bool;
    /// Number of recorded diagnostics.
    pub fn len(&self) -> usize;
}
impl From<Diagnostic> for VerifyErrors {}

/// Minimal orthogonal single-step GPU command buffer IR, typed-ID builders, and static verification.
pub mod step {
    // --- Contracts & Entrypoints ---

    /// Fluent builder for one `CallDecl`.
    // traits: Clone, Debug, Send, Sync
    pub struct CallBuilder { /* opaque */ }
    impl CallBuilder {
        /// Appends a zero-offset buffer argument.
        pub fn buf(&mut self, buf: BufId) -> &mut Self;
        /// Appends a byte-offset buffer argument.
        pub fn buf_at(&mut self, buf: BufId, byte_offset: impl Into<DimExpr>) -> &mut Self;
        /// Appends a zero-offset persistent state pool argument.
        pub fn state(&mut self, state: StateId) -> &mut Self;
        /// Appends a byte-offset persistent state pool argument.
        pub fn state_at(&mut self, state: StateId, byte_offset: impl Into<DimExpr>) -> &mut Self;
        /// Appends a `Dim` argument.
        pub fn dim(&mut self, expr: impl Into<DimExpr>) -> &mut Self;
        /// Appends a typed scalar constant argument.
        pub fn scalar_const(&mut self, val: ScalarConst) -> &mut Self;
        /// Appends an `f32` constant argument.
        pub fn const_f32(&mut self, val: f32) -> &mut Self;
        /// Sets the concurrency lane for this call (default `0`).
        pub fn lane(&mut self, lane: u32) -> &mut Self;
        /// Adds explicit cross-lane happens-before dependencies on earlier [`CallId`]s.
        pub fn after(&mut self, deps: impl IntoIterator<Item = CallId>) -> &mut Self;
    }

    /// Typed configurator for a cross-GPU collective `LaunchSpec` appended via [`OpBuilder::collective`].
    // traits: Send, Sync
    pub struct CollectiveLaunchBuilder<'a>(/* private */);
    impl CollectiveLaunchBuilder<'_> {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
    }

    /// Typed configurator for a cuBLASLt GEMM `LaunchSpec` appended via [`OpBuilder::gemm`].
    // traits: Send, Sync
    pub struct GemmLaunchBuilder<'a>(/* private */);
    impl GemmLaunchBuilder<'_> {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
        /// Enables or disables transposition of operand `A`.
        pub fn trans_a(&mut self, enable: bool) -> &mut Self;
        /// Enables or disables transposition of operand `B`.
        pub fn trans_b(&mut self, enable: bool) -> &mut Self;
        /// Enables or disables accumulation into output `D` (`D += op(A) @ op(B)`).
        pub fn accumulate(&mut self, enable: bool) -> &mut Self;
        /// Attaches an optional device `F32` scalar tensor scale for FP8 operand `A`.
        pub fn scale_a(&mut self, scale: ResourceSlice) -> &mut Self;
        /// Attaches an optional device `F32` scalar tensor scale for FP8 operand `B`.
        pub fn scale_b(&mut self, scale: ResourceSlice) -> &mut Self;
        /// Enables or disables Hopper FP8 fast accumulation (`CUBLASLT_MATMUL_DESC_FAST_ACCUM`).
        pub fn fast_accum(&mut self, enable: bool) -> &mut Self;
    }

    /// Typed configurator for a bare CUDA kernel `LaunchSpec` appended via [`OpBuilder::kernel`].
    // traits: Send, Sync
    pub struct KernelLaunchBuilder<'a>(/* private */);
    impl KernelLaunchBuilder<'_> {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
        /// Configures dynamic shared memory bytes on this kernel launch.
        pub fn shared_mem(&mut self, bytes: impl Into<DimExpr>) -> &mut Self;
        /// Configures thread-block cluster dimensions on this kernel launch.
        pub fn cluster(&mut self, dims: [u32; 3]) -> &mut Self;
        /// Enables or disables Programmatic Dependent Launch (`pdl`) on this kernel launch.
        pub fn pdl(&mut self, enable: bool) -> &mut Self;
    }

    /// Fluent builder for constructing a self-contained `OpDecl`.
    // traits: Clone, Debug, Send, Sync
    pub struct OpBuilder { /* opaque */ }
    impl OpBuilder {
        /// Adds a typed `Buffer` formal parameter and returns its [`ParamIdx`].
        pub fn buf(&mut self, name: impl Into<String>, dtype: DType, access: Access) -> ParamIdx;
        /// Adds a `State` formal parameter and returns its [`ParamIdx`].
        pub fn state(&mut self, name: impl Into<String>, access: Access) -> ParamIdx;
        /// Adds an unsigned `Dim` formal parameter and returns its [`ParamIdx`].
        pub fn dim(&mut self, name: impl Into<String>) -> ParamIdx;
        /// Adds a per-call typed scalar `Const` parameter and returns its [`ParamIdx`].
        pub fn scalar_const(&mut self, name: impl Into<String>, dtype: DType) -> ParamIdx;
        /// Declares an op-local temporary buffer unified into the shared workspace arena.
        pub fn local(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> LocalIdx;
        /// Appends a bare CUDA kernel launch and returns a typed [`KernelLaunchBuilder`].
        pub fn kernel(&mut self, module: ModuleId, entry: impl Into<String>, grid: [DimExpr; 3], block: [u32; 3], args: Vec<KernelArg>) -> KernelLaunchBuilder<'_>;
        /// Appends a 1D-grid/1D-block bare CUDA kernel launch (`grid = [gx, 1, 1]`, `block = [bx, 1, 1]`).
        pub fn kernel_1d(&mut self, module: ModuleId, entry: impl Into<String>, grid_x: impl Into<DimExpr>, block_x: u32, args: Vec<KernelArg>) -> KernelLaunchBuilder<'_>;
        /// Appends a structured cuBLASLt GEMM action (`D = op(A) @ op(B)`) and returns a typed
        /// [`GemmLaunchBuilder`].
        pub fn gemm(&mut self, a: ResourceSlice, b: ResourceSlice, d: ResourceSlice, m: impl Into<DimExpr>, n: impl Into<DimExpr>, k: impl Into<DimExpr>) -> GemmLaunchBuilder<'_>;
        /// Appends a structured cross-GPU collective action (`lane 0` enforced by verifier) and
        /// returns a typed [`CollectiveLaunchBuilder`].
        pub fn collective(&mut self, op: CollectiveOp, group: GroupId, src: ResourceSlice, dst: ResourceSlice, count: impl Into<DimExpr>) -> CollectiveLaunchBuilder<'_>;
        /// Appends a point-to-point send to `peer` in `group` (`lane 0` enforced by verifier) and
        /// returns a typed [`CollectiveLaunchBuilder`].
        pub fn send(&mut self, group: GroupId, peer: u32, src: ResourceSlice, count: impl Into<DimExpr>) -> CollectiveLaunchBuilder<'_>;
        /// Appends a point-to-point receive from `peer` in `group` (`lane 0` enforced by verifier) and
        /// returns a typed [`CollectiveLaunchBuilder`].
        pub fn recv(&mut self, group: GroupId, peer: u32, dst: ResourceSlice, count: impl Into<DimExpr>) -> CollectiveLaunchBuilder<'_>;
    }

    /// Fluent builder for constructing a `ProgramDecl`'s call DAG.
    // traits: Clone, Debug, Send, Sync
    pub struct ProgramBuilder { /* opaque */ }
    impl ProgramBuilder {
        /// Returns the number of calls appended so far.
        pub fn len(&self) -> usize;
        /// Returns `true` when no calls have been appended yet.
        pub fn is_empty(&self) -> bool;
        /// Appends one op invocation configured via [`CallBuilder`] and returns its stable [`CallId`].
        pub fn call(&mut self, op: OpId, build: impl FnOnce(&mut CallBuilder)) -> CallId;
    }

    /// Ergonomic typed-ID builder for assembling [`StepGraph`] objects programmatically.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct StepBuilder { /* opaque */ }
    impl StepBuilder {
        /// Creates an empty [`StepBuilder`].
        pub fn new() -> Self;
        /// Declares a dynamic runtime scalar dimension in `1..=max` and returns its [`VarId`].
        pub fn var(&mut self, name: impl Into<String>, max: u64) -> VarId;
        /// Declares a dynamic runtime scalar dimension in `0..=max` (permitting `0` for optional
        /// `when`-guarded subgraphs such as multimodal vision encoders) and returns its [`VarId`].
        pub fn var_from_zero(&mut self, name: impl Into<String>, max: u64) -> VarId;
        /// Declares an SPMD topology rank group and returns its [`GroupId`].
        pub fn group(&mut self, name: impl Into<String>, size: u32) -> GroupId;
        /// Marks a previously declared GPU buffer as exported (`export = true`) for peer access.
        pub fn export_buffer(&mut self, buf: BufId);
        /// Declares a read-only `Io(In)` step input buffer.
        pub fn input(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a write-only `Io(Out)` step output buffer.
        pub fn output(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a read-write `Io(InOut)` step buffer.
        pub fn inout(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares an externally loaded resident `Weight` buffer with static shape.
        pub fn weight(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares an externally loaded, device-mapped (`UVA`) pinned host-memory `Weight` buffer
        /// with static shape (zero HBM footprint; readable via scalar kernel pointers only).
        pub fn host_weight(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a GPU-derived resident `Weight` buffer initialized by a `ProgramKind::Init` program.
        pub fn weight_derived(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a load-time temporary `Staging` checkpoint buffer (readable only in `Init`).
        pub fn staging(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a step-local `Workspace` scratch buffer eligible for shared-arena reuse.
        pub fn workspace(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a persistent cross-step `Carry` buffer with static shape.
        pub fn carry(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a read-only multi-GPU `Peer` base-address table (`u64[group.size]`) targeting the
        /// exported unicast VMM buffer `target`.
        pub fn peer_table(&mut self, name: impl Into<String>, group: GroupId, target: BufId) -> BufId;
        /// Declares a hardware NVSwitch `Multicast` VA alias (`cuMulticast*`) targeting the exported
        /// unicast VMM buffer `target` across topology `group`.
        pub fn multicast_buffer(&mut self, name: impl Into<String>, group: GroupId, target: BufId) -> BufId;
        /// Declares an opaque dynamic persistent state pool (`Paged` or `PerSeq`).
        pub fn state(&mut self, name: impl Into<String>, kind: StateKind, export: bool, shard: Option<StateShardDecl>) -> StateId;
        /// Declares a local non-exported, unsharded [`StateKind::Paged`] persistent state pool.
        pub fn paged_state(&mut self, name: impl Into<String>, bytes_per_token: u64, tokens_per_page: u32) -> StateId;
        /// Declares a local non-exported, unsharded [`StateKind::PerSeq`] persistent state pool.
        pub fn per_seq_state(&mut self, name: impl Into<String>, bytes_per_seq: u64) -> StateId;
        /// Computes the merged physical frame stride in bytes across all [`StateKind::Paged`] states
        /// declared so far (128 B plane alignment, 4096 B frame alignment).
        pub fn paged_frame_bytes(&self) -> Result<Option<u64>, Diagnostic>;
        /// Computes the merged physical frame stride in bytes across all [`StateKind::PerSeq`] states
        /// declared so far (128 B plane alignment, 4096 B frame alignment).
        pub fn per_seq_frame_bytes(&self) -> Result<Option<u64>, Diagnostic>;
        /// Declares a content-addressed `.cubin` or `.nv_fatbin` device module.
        pub fn module(&mut self, name: impl Into<String>, sha256: impl Into<String>, source: impl Into<String>, kind: ModuleKind, target_sm: impl Into<String>) -> ModuleId;
        /// Declares a self-contained reusable op using an [`OpBuilder`] closure and returns its [`OpId`].
        pub fn op(&mut self, name: impl Into<String>, build: impl FnOnce(&mut OpBuilder)) -> OpId;
        /// Declares a load-time `ProgramKind::Init` program and returns its [`ProgramId`].
        pub fn init_program(&mut self, name: impl Into<String>, build: impl FnOnce(&mut ProgramBuilder)) -> ProgramId;
        /// Declares a per-step `ProgramKind::Step` program and returns its [`ProgramId`].
        pub fn step_program(&mut self, name: impl Into<String>, graph_capture: bool, build: impl FnOnce(&mut ProgramBuilder)) -> ProgramId;
        /// Returns the built unverified [`StepGraph`].
        pub fn build(self) -> StepGraph;
        /// Builds and runs exhaustive static verification, returning [`VerifiedStepGraph`].
        pub fn verify(self) -> Result<VerifiedStepGraph, VerifyErrors>;
    }

    /// Complete single-step GPU command buffer specification.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepGraph(/* private */);
    impl StepGraph {
        /// Looks up a variable ID by declared name.
        pub fn var_id(&self, name: &str) -> Option<VarId>;
        /// Looks up a topology group ID by declared name.
        pub fn group_id(&self, name: &str) -> Option<GroupId>;
        /// Looks up a buffer ID by declared name.
        pub fn buf_id(&self, name: &str) -> Option<BufId>;
        /// Looks up a state ID by declared name.
        pub fn state_id(&self, name: &str) -> Option<StateId>;
        /// Looks up a module ID by declared name.
        pub fn module_id(&self, name: &str) -> Option<ModuleId>;
        /// Looks up an op ID by declared name.
        pub fn op_id(&self, name: &str) -> Option<OpId>;
        /// Looks up a program ID by declared name.
        pub fn program_id(&self, name: &str) -> Option<ProgramId>;
        /// Computes the merged physical frame stride in bytes across all declared
        /// [`StateKind::Paged`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
        /// when no paged state is declared.
        pub fn paged_frame_bytes(&self) -> Result<Option<u64>, Diagnostic>;
        /// Computes the merged physical frame stride in bytes across all declared
        /// [`StateKind::PerSeq`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
        /// when no per-sequence state is declared.
        pub fn per_seq_frame_bytes(&self) -> Result<Option<u64>, Diagnostic>;
    }

    /// Proof-carrying wrapper around a [`StepGraph`] that has passed full static verification.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct VerifiedStepGraph(/* private */);
    impl VerifiedStepGraph {
        /// Borrows the verified underlying [`StepGraph`].
        pub fn graph(&self) -> &StepGraph;
        /// Consumes the proof wrapper and returns the inner [`StepGraph`].
        pub fn into_inner(self) -> StepGraph;
        /// Deterministic SHA-256 content digest over the canonical JSON serialization of the graph.
        pub fn digest(&self) -> [u8; 32];
        /// Lowercase 64-character hex encoding of [`VerifiedStepGraph::digest`].
        pub fn digest_hex(&self) -> String;
    }

    /// Runs exhaustive single-pass static verification over `graph`, collecting every error
    /// rather than stopping at the first failure.
    pub fn verify(graph: StepGraph) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Statically verifies that `candidate` preserves all hot-swap (`swap_graph`) compatibility
    /// invariants relative to `base`: identical topology groups, dynamic states, resident
    /// `Weight`/`Staging`/`Carry` buffers, and `Init` programs (with their invoked ops and modules).
    pub fn verify_swap_graph_compatible(base: &StepGraph, candidate: &StepGraph) -> Result<(), VerifyErrors>;

    // --- Core Types & Descriptors ---

    /// Field packed at a fixed byte offset inside a C-ABI kernel parameter struct.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PackField {
        pub byte_offset: u32,
        pub width_bytes: u32,
        pub value: Box<KernelArg>,
    }

    /// Declarative byte-packed parameter struct for direct bare-kernel ABI binding.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PackStruct {
        pub total_bytes: u32,
        pub fields: Vec<PackField>,
    }

    /// Byte-offset slice into an [`OpResource`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ResourceSlice {
        pub resource: OpResource,
        pub byte_offset: DimExpr,
    }
    impl ResourceSlice {
        /// Zero-offset slice referencing formal parameter `idx`.
        pub const fn param(idx: ParamIdx) -> Self;
        /// Zero-offset slice referencing op-local temporary `idx`.
        pub const fn local(idx: LocalIdx) -> Self;
        /// Attaches a byte offset expression to this resource slice.
        pub fn at_byte_offset(self, byte_offset: impl Into<DimExpr>) -> Self;
    }

    /// Declarative 128-byte TMA tensor map encoded via `cuTensorMapEncodeTiled` (at load time when
    /// constant or per bucketed capture/launch when dynamic).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TensorMapDecl {
        pub base: OpResource,
        pub dtype: DType,
        pub dims: Vec<DimExpr>,
        pub box_dims: Vec<u32>,
        pub strides: Vec<DimExpr>,
        pub swizzle: SwizzleMode,
    }

    /// Access direction shared by `BufferKind::Io` and `OpParam`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum Access {
        In,
        Out,
        InOut,
    }
    impl Access {
        /// Returns `true` when this access reads the resource.
        pub const fn is_read(self) -> bool;
        /// Returns `true` when this access writes the resource.
        pub const fn is_write(self) -> bool;
    }

    /// Built-in cross-GPU collective operation executed via NCCL on `lane == 0`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum CollectiveOp {
        AllReduce,
        AllGather,
        ReduceScatter,
        AllToAll,
        Broadcast {
            root: u32,
        },
        RingSendRecv {
            delta: u32,
        },
    }

    /// Strongly typed buffer, scalar, and TMA element data types.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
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
    impl DType {
        /// Element width in bits (4 for packed FP4).
        pub const fn element_bits(self) -> u64;
        /// Exact byte width for byte-addressable scalar types (`None` for sub-byte FP4).
        pub const fn scalar_bytes(self) -> Option<u32>;
        /// Maximum unsigned value representable by an integer scalar dtype (`None` for floats / sub-byte).
        pub const fn max_int_value(self) -> Option<u64>;
        /// Computes total byte size for `count` packed elements (rounding up for packed sub-byte types).
        pub fn bytes_for_elements(self, count: u64) -> Option<u64>;
    }

    /// Closed monotone unsigned arithmetic expression for buffer shapes, launch grids, shared memory,
    /// byte offsets, and kernel integer dimensions.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum DimExpr {
        Const(u64),
        Var(VarId),
        Param(ParamIdx),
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
    impl DimExpr {
        /// Constant `u64` expression.
        pub const fn constant(v: u64) -> Self;
        /// Reference to graph-level runtime variable `id`.
        pub const fn var(id: VarId) -> Self;
        /// Reference to op-local `ParamKind::Dim` parameter `idx`.
        pub const fn param(idx: ParamIdx) -> Self;
        /// Reference to the 0-based SPMD rank index (`0..group.size`) within topology `group`.
        pub const fn rank(group: GroupId) -> Self;
        /// Computes `ceil_div(self, divisor)`.
        pub fn ceil_div(self, divisor: u64) -> Self;
        /// Computes `self * rhs` with constant-folding when both sides are constants.
        pub fn mul_expr(self, rhs: impl Into<DimExpr>) -> Self;
        /// Computes `self + rhs` with constant-folding when both sides are constants.
        pub fn add_expr(self, rhs: impl Into<DimExpr>) -> Self;
        /// Computes `clamp(self, start, len)` mapping into `[0, len]`.
        pub fn clamp(self, start: u64, len: u64) -> Self;
        /// Builds the product of a list of shape dimensions (`1` when empty).
        pub fn product(dims: &[DimExpr]) -> Self;
        /// Returns `true` when this expression is a rank-invariant constant (no `Var`, `Param`, or `Rank`).
        pub fn is_const(&self) -> bool;
        /// Returns `true` when this expression contains no runtime `Var` or `Param` references
        /// (allowing load-time-resolved `DimExpr::Rank`).
        pub fn has_no_runtime_vars(&self) -> bool;
        /// Returns `true` when this expression references any `DimExpr::Rank`.
        pub fn contains_rank(&self) -> bool;
    }
    impl From<ParamIdx> for DimExpr {}
    impl From<VarId> for DimExpr {}
    impl From<u64> for DimExpr {}
    impl Add for DimExpr { type Output = DimExpr; }
    impl Add<u64> for DimExpr { type Output = DimExpr; }
    impl Mul for DimExpr { type Output = DimExpr; }
    impl Mul<u64> for DimExpr { type Output = DimExpr; }

    /// Strongly typed argument passed to a bare CUDA kernel launch.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum KernelArg {
        Slice(ResourceSlice),
        Dim {
            expr: DimExpr,
            dtype: DType,
        },
        Const(ScalarConst),
        ParamConst(ParamIdx),
        Pack(PackStruct),
        TensorMap(TensorMapDecl),
    }
    impl KernelArg {
        /// Zero-offset device pointer argument referencing formal parameter `idx`.
        pub const fn param(idx: ParamIdx) -> Self;
        /// Zero-offset device pointer argument referencing op-local temporary `idx`.
        pub const fn local(idx: LocalIdx) -> Self;
        /// 32-bit unsigned integer dimension argument.
        pub fn dim_u32(expr: impl Into<DimExpr>) -> Self;
        /// 32-bit signed integer dimension argument.
        pub fn dim_i32(expr: impl Into<DimExpr>) -> Self;
        /// 64-bit unsigned integer dimension argument.
        pub fn dim_u64(expr: impl Into<DimExpr>) -> Self;
        /// Constant `f32` argument.
        pub fn const_f32(value: f32) -> Self;
    }

    /// Binary format of an offline-compiled device module artifact.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ModuleKind {
        Cubin,
        NvFatbin,
    }

    /// Resource handle inside an `OpDecl` (either a formal parameter or an op-local temporary).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum OpResource {
        Param(ParamIdx),
        Local(LocalIdx),
    }

    /// Strongly typed scalar constant passed to a bare CUDA kernel or op `Const` parameter.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ScalarConst {
        F32(u32),
        F16(u16),
        BF16(u16),
        I8(i8),
        I32(i32),
        I64(i64),
        U8(u8),
        U16(u16),
        U32(u32),
        U64(u64),
    }
    impl ScalarConst {
        /// Constructs a [`ScalarConst::F32`] from an `f32` value.
        pub fn f32(v: f32) -> Self;
        /// Returns the matching [`DType`].
        pub const fn dtype(self) -> DType;
        /// Returns the exact little-endian ABI byte width.
        pub const fn byte_width(self) -> usize;
    }

    /// Opaque dynamic persistent state pool layout managed by the runtime state pool.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum StateKind {
        Paged {
            bytes_per_token: u64,
            tokens_per_page: u32,
        },
        PerSeq {
            bytes_per_seq: u64,
        },
    }

    /// Distributed sharding mode referencing a topology group.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum StateShardDecl {
        ByPosition {
            group: GroupId,
        },
        ByHeads {
            group: GroupId,
            segments: u32,
        },
    }

    /// TMA swizzle pattern for `cuTensorMapEncodeTiled`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum SwizzleMode {
        None,
        B32,
        B64,
        B128,
    }

    /// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
    pub fn sha256_hex(bytes: &[u8]) -> String;

    // --- Typed IDs, Constants & Errors ---

    /// Typed handle referencing a `BufferDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct BufId(pub u32);
    impl BufId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Stable typed handle identifying a `CallDecl` within a `ProgramDecl`.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct CallId(pub u32);
    impl CallId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed handle referencing a `GroupDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct GroupId(pub u32);
    impl GroupId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed index referencing a `LocalTempDecl` inside an `OpDecl`.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct LocalIdx(pub u16);
    impl LocalIdx {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed handle referencing a `ModuleDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct ModuleId(pub u32);
    impl ModuleId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed handle referencing an `OpDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct OpId(pub u32);
    impl OpId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed index referencing an `OpParam` inside an `OpDecl`.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct ParamIdx(pub u16);
    impl ParamIdx {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }
    impl Add<u64> for ParamIdx { type Output = DimExpr; }
    impl Mul<u64> for ParamIdx { type Output = DimExpr; }

    /// Typed handle referencing a `ProgramDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct ProgramId(pub u32);
    impl ProgramId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed handle referencing a `StateDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct StateId(pub u32);
    impl StateId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed handle referencing a `VarDecl` in a [`StepGraph`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct VarId(pub u32);
    impl VarId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }
    impl Add<u64> for VarId { type Output = DimExpr; }
    impl Mul<u64> for VarId { type Output = DimExpr; }
}

/// Declarative checkpoint weight bindings, SPMD rank sharding, and safetensors utilities.
pub mod weights {
    // --- Contracts & Entrypoints ---

    /// Per-rank group assignment for SPMD weight sharding (`WeightBind::Shard` and `WeightBind::ByGroup`)
    /// and orthogonal multi-dimensional topology meshes (e.g. `TP × EP`).
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RankAssignment { /* opaque */ }
    impl RankAssignment {
        /// Creates an empty single-device assignment (every group defaults to rank 0 of 1).
        pub fn single_gpu() -> Self;
        /// Returns the explicit `(rank, world_size)` map for all assigned topology groups.
        pub fn groups(&self) -> &BTreeMap<String, (u32, u32)>;
        /// Assigns `(rank, world_size)` for topology `group` within default subgroup `0`, clearing any
        /// previous non-zero subgroup identifier for `group`.
        pub fn with_group(self, group: impl Into<String>, rank: u32, world_size: u32) -> Result<Self, Diagnostic>;
        /// Assigns `(rank, world_size)` for topology `group` within orthogonal communicator
        /// `subgroup_id` (for 2D/ND meshes such as `TP × EP`).
        pub fn with_subgroup(self, group: impl Into<String>, rank: u32, world_size: u32, subgroup_id: u32) -> Result<Self, Diagnostic>;
        /// Returns the orthogonal subgroup identifier for `group` (defaults to `0`).
        pub fn subgroup_id(&self, group: &str) -> u32;
        /// Resolves `(rank, world_size)` for `group`.
        pub fn resolve(&self, group: &str) -> Result<(u32, u32), Diagnostic>;
        /// Validates this rank assignment against a [`StepGraph`]'s declared topology groups.
        pub fn validate_for_graph(&self, graph: &StepGraph) -> Result<Self, Diagnostic>;
    }

    /// External checkpoint binding map associating `StepGraph` `Weight(External)` and `Staging`
    /// buffer names with their [`WeightBind`] source expressions.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightBindings {
        pub bindings: BTreeMap<String, WeightBind>,
    }
    impl WeightBindings {
        /// Creates an empty [`WeightBindings`] map.
        pub fn new() -> Self;
        /// Binds buffer `buffer_name` to `bind`.
        pub fn bind(self, buffer_name: impl Into<String>, bind: WeightBind) -> Self;
        /// Looks up the [`WeightBind`] for `buffer_name`.
        pub fn get(&self, buffer_name: &str) -> Option<&WeightBind>;
        /// Statically validates that `self` covers every `Weight { origin: External | HostMapped }` and
        /// `Staging` buffer in `verified`, rejects bindings on non-checkpoint buffers, and validates
        /// every recursive `WeightBind` node against the graph's declared topology groups.
        pub fn validate_against_graph(&self, verified: &VerifiedStepGraph) -> Result<(), VerifyErrors>;
    }

    // --- Core Types & Descriptors ---

    /// Declarative checkpoint weight binding syntax supporting both single-GPU and multi-GPU loaders.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum WeightBind {
        Tensor {
            source_name: String,
        },
        Shard {
            source: Box<WeightBind>,
            group: String,
            axis: u32,
        },
        Concat {
            sources: Vec<WeightBind>,
            axis: u32,
        },
        Interleave {
            sources: Vec<WeightBind>,
            group_size: u32,
        },
        ByGroup {
            group: String,
            per_rank: Vec<WeightBind>,
        },
    }
    impl WeightBind {
        /// Direct unsharded binding of a single checkpoint tensor.
        pub fn tensor(source_name: impl Into<String>) -> Self;
        /// Composes an N-D shard along `axis` across topology `group` over `self`.
        pub fn shard(self, group: impl Into<String>, axis: u32) -> Self;
        /// Concatenates multiple checkpoint tensor bindings along `axis`.
        pub fn concat(axis: u32, sources: Vec<WeightBind>) -> Self;
    }

    /// Writes a deterministic `.safetensors` file to `path` (used by tests and fixture generators).
    pub fn write_safetensors(path: impl AsRef<Path>, tensors: &BTreeMap<String, (DType, Vec<u64>, Vec<u8>)>) -> Result<(), Diagnostic>;
}

/// Model-package contract, serving-role bindings, step batch I/O, and tokenizer hooks.
pub mod model {
    // --- Contracts & Entrypoints ---

    /// Core pure-CPU contract implemented by every standalone model package.
    pub trait ModelPackage: Send + Sync {
        /// Stable model package identifier (typically `env!("CARGO_PKG_NAME")`) used to bind
        /// profile manifests to their owning standalone model package.
        fn package_id(&self) -> &str;
        /// Advertised northbound engine capabilities (sampling, logprobs, max context, parser hint).
        fn capabilities(&self) -> Capabilities;
        /// External serving-role bindings mapping `StepGraph` buffers and programs to serving roles.
        fn serving_bindings(&self) -> ServingBindings;
        /// External checkpoint weight bindings mapping `Weight(External)` and `Staging` buffers to
        /// safetensors/checkpoint source expressions.
        fn weight_bindings(&self) -> WeightBindings;
        /// Returns the package's conservative pure-data reference [`StepGraph`].
        fn reference_graph(&self) -> StepGraph;
        /// Host-side dynamic control flow selecting the active step program and staging inputs.
        fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch;
    }

    /// Minimal model-supplied tokenizer hook bridging CLI/corpus text inputs and token IDs
    /// while keeping the shared core 100% model-agnostic and frontend-free.
    pub trait ModelTokenizer: Send + Sync {
        /// Encodes a structured chat conversation into rendered model prompt tokens.
        fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, Diagnostic>;
        /// Encodes a plain user text string into rendered prompt tokens (for `run --prompt`).
        fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic>;
        /// Decodes generated token IDs back into human-readable text.
        fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic>;
    }

    /// External serving-role binding map pairing a model package's `StepGraph` buffer and program
    /// names with northbound serving roles.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ServingBindings {
        pub inputs: BTreeMap<InputRole, String>,
        pub outputs: BTreeMap<OutputRole, String>,
        pub program_batches: BTreeMap<String, BatchRole>,
    }
    impl ServingBindings {
        /// Creates an empty [`ServingBindings`] table.
        pub fn new() -> Self;
        /// Binds an [`InputRole`] to buffer `buffer_name`.
        pub fn input(self, role: InputRole, buffer_name: impl Into<String>) -> Self;
        /// Binds an [`OutputRole`] to buffer `buffer_name`.
        pub fn output(self, role: OutputRole, buffer_name: impl Into<String>) -> Self;
        /// Binds a `Step` program `program_name` to `batch_role`.
        pub fn program_batch(self, program_name: impl Into<String>, batch_role: BatchRole) -> Self;
    }

    // --- Core Types & Descriptors ---

    /// Batch role metadata attached to a `Step` program for model-agnostic driver projection.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BatchRole {
        pub tokens_var: String,
        pub seqs_var: Option<String>,
    }
    impl BatchRole {
        /// Declares a batch role tracked solely by a token-count variable.
        pub fn tokens(tokens_var: impl Into<String>) -> Self;
        /// Declares a batch role tracked by both token-count and sequence-count variables.
        pub fn tokens_and_seqs(tokens_var: impl Into<String>, seqs_var: impl Into<String>) -> Self;
    }

    /// Engine capability advertisement inspected by frontends before accepting requests.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct Capabilities {
        pub supports_sampling: bool,
        pub supports_logprobs: bool,
        pub supports_logit_mask: bool,
        pub max_context_tokens: usize,
        pub tool_parser_hint: Option<String>,
        pub requires_turn_boundaries: bool,
        pub max_speculative_tokens: usize,
        pub supported_modalities: Vec<MediaModality>,
        pub batch_invariant: bool,
    }
    impl Capabilities {
        /// Validates a [`QueuedRequest`] against advertised engine capabilities.
        pub fn validate_request(&self, req: &QueuedRequest) -> Result<(), RejectReason>;
    }

    /// Single conversation message shared across chat rendering, CLI tooling, and corpora.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ChatMessage {
        pub role: ChatRole,
        pub content: String,
    }

    /// Model-agnostic multimodal payload span aligned to placeholder token positions.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct MediaSpan {
        pub start_pos: usize,
        pub token_len: usize,
        pub modality: MediaModality,
        pub content_sha256: [u8; 32],
    }
    impl MediaSpan {
        /// Returns the exclusive end token position covered by this span.
        pub const fn end_pos(&self) -> usize;
    }

    /// Per-request token sampling parameters.
    // traits: Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SamplingParams {
        pub temperature: f32,
        pub top_p: f32,
        pub top_k: u32,
        pub seed: u64,
    }
    impl SamplingParams {
        /// Deterministic greedy decoding (`temperature = 0.0`).
        pub const fn greedy() -> Self;
        /// Returns `true` when greedy argmax decoding is requested.
        pub fn is_greedy(&self) -> bool;
        /// Validates numeric ranges of sampling parameters (rejecting NaN, infinities, negative
        /// temperature, or out-of-range `top_p`).
        pub fn validate(&self) -> Result<(), RejectReason>;
    }

    /// Outcome of verifying `K` speculative draft tokens against `K + 1` target logits rows.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SpeculativeVerifyResult {
        pub accepted_drafts: usize,
        pub bonus_token: u32,
    }

    /// Host-side batch metadata handed to [`ModelPackage::plan_step`] before GPU enqueue.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepBatch {
        pub tokens: Vec<u32>,
        pub positions: Vec<u32>,
        pub token_seq_indices: Vec<u32>,
        pub seq_lens: Vec<u32>,
        pub query_lens: Vec<u32>,
        pub page_tables: BTreeMap<String, Vec<u32>>,
        pub slot_ids: BTreeMap<String, Vec<u32>>,
        pub seq_media_spans: Vec<Vec<MediaSpan>>,
        pub seq_custom_inputs: Vec<Arc<BTreeMap<String, Vec<u8>>>>,
    }

    /// Program selection returned by [`ModelPackage::plan_step`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepDispatch {
        pub program_name: String,
    }
    impl StepDispatch {
        /// Selects `program_name` inside the active graph.
        pub fn program(program_name: impl Into<String>) -> Self;
    }

    /// Named runtime variables and host byte payloads populated by [`ModelPackage::plan_step`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct StepInputs {
        pub vars: BTreeMap<String, u64>,
        pub buffers: BTreeMap<String, Vec<u8>>,
        // ... private fields
    }
    impl StepInputs {
        /// Clears all variables and input buffer payloads while retaining buffer heap allocations
        /// for subsequent steps.
        pub fn clear(&mut self);
        /// Sets a dynamic scalar variable value.
        pub fn set_var(&mut self, name: impl Into<String>, value: u64);
        /// Encodes a slice of `u32` values into little-endian bytes for input buffer `name`.
        pub fn set_u32_slice(&mut self, name: impl Into<String>, values: &[u32]);
        /// Encodes a slice of `f32` values into little-endian bytes for input buffer `name`.
        pub fn set_f32_slice(&mut self, name: impl Into<String>, values: &[f32]);
        /// Inserts raw bytes for input buffer `name`.
        pub fn set_bytes(&mut self, name: impl Into<String>, bytes: Vec<u8>);
    }

    /// Role of one message in a model-agnostic structured conversation.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ChatRole {
        System,
        User,
        Assistant,
        Tool,
    }
    impl ChatRole {
        /// Canonical lowercase role label.
        pub const fn as_str(self) -> &'static str;
    }

    /// Conversation turn-boundary metadata forwarded from chat rendering.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum History {
        Flat,
        Boundary {
            turn_end_tokens: Vec<usize>,
        },
    }
    impl History {
        /// Validates that turn boundaries are strictly ascending and within `prompt_tokens`.
        pub fn validate(&self, prompt_tokens: usize) -> Result<(), RejectReason>;
    }

    /// Semantic input buffer role projected by the model-agnostic serving/CLI driver.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum InputRole {
        TokenIds,
        Positions,
        TokenSeqIndices,
        PageTable {
            state: String,
        },
        SlotIds {
            state: String,
        },
        SeqLens,
        QueryLens,
        SamplingSeeds,
        SamplingTemps,
        LogitMask,
        Custom(String),
    }

    /// Multimodal content kind tagged onto a contiguous span of placeholder tokens.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub enum MediaModality {
        Image,
        Video,
        Audio,
        Custom(u16),
    }

    /// Semantic output buffer role projected by the model-agnostic serving/CLI driver.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum OutputRole {
        Logits,
        SampledTokens,
        Logprobs,
        DraftTokens,
        DraftLogits,
        Custom(String),
    }

    /// Packs per-sequence page tables into a contiguous `[seqs, max_pages_per_seq]` buffer,
    /// zero-padding shorter tables and truncating tables exceeding `max_pages_per_seq`.
    pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32>;

    /// Exact-distribution speculative rejection and residual sampler (Leviathan / Chen).
    pub fn verify_speculative_tokens(draft_tokens: &[u32], target_logits_rows: &[&[f32]], draft_logits_rows: Option<&[&[f32]]>, params: &SamplingParams, base_step_nonce: u64) -> Result<SpeculativeVerifyResult, Diagnostic>;

    // --- Typed IDs, Constants & Errors ---

    /// Permanently reserved slot index used by kernels for invalid or padded rows.
    pub const NULL_SLOT_ID: u32 = 0u32;
}
