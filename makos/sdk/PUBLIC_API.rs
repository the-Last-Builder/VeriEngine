// AUTO-GENERATED PUBLIC INTERFACE HEADER for `makos` (`makos/sdk`) — DO NOT EDIT MANUALLY.
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// This file is a single-file interface reference (analogous to a C/C++ public header)
// listing every public module, struct field, enum variant, trait, key trait impl,
// constant, and function exposed by `makos`, with all implementation bodies stripped.
//
// Default features are 100% pure-CPU (`step`, `weights`, `model`, `policy`).
// Optional features: `cli` (`app`), `serve` (`serve`).
// For JSON/TOML wire schemas (`OpCandidate`, `OptRecipe`, `ProfileManifest`, `KernelIndex`),
// see `makos/sdk/SCHEMAS.md`. For dev-only test harnesses, see `makos/testing/TESTING_API.rs`.

/// Minimal orthogonal single-step GPU command buffer IR, typed-ID builders, and static verification.
pub mod step {
    /// Typed handle referencing a [`BufferDecl`] in [`StepGraph::buffers`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct BufId(pub u32);
    impl BufId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Strongly typed buffer declaration with explicit element shape.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BufferDecl {
        pub name: String,
        pub kind: BufferKind,
        pub dtype: DType,
        pub shape: Vec<DimExpr>,
        pub export: bool,
    }
    impl BufferDecl {
        /// Returns the total element count expression (`product(shape)`).
        pub fn element_count_expr(&self) -> DimExpr;
        /// Evaluates the exact static maximum byte size of this buffer.
        pub fn max_bytes(&self, vars: &[VarDecl]) -> Result<u64, DimExprError>;
        /// Evaluates the runtime byte size of this buffer for concrete variable values.
        pub fn eval_bytes(&self, var_vals: &[u64]) -> Result<u64, DimExprError>;
    }

    /// Fluent builder for one [`CallDecl`].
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

    /// Single op invocation within a program, with stable [`CallId`], concurrency `lane`, and `after` edges.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CallDecl {
        pub id: CallId,
        pub op: OpId,
        pub args: Vec<CallArg>,
        pub lane: u32,
        pub after: Vec<CallId>,
    }

    /// Stable typed handle identifying a [`CallDecl`] within a [`ProgramDecl`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct CallId(pub u32);
    impl CallId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed configurator for a cross-GPU collective [`LaunchSpec`] appended via [`OpBuilder::collective`].
    // traits: Send, Sync
    pub struct CollectiveLaunchBuilder<'a>(/* private */);
    impl CollectiveLaunchBuilder<'_> {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
    }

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

    /// Typed configurator for a cuBLASLt GEMM [`LaunchSpec`] appended via [`OpBuilder::gemm`].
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
    }

    /// SPMD rank-group topology declaration shared across all ranks.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct GroupDecl {
        pub name: String,
        pub size: u32,
    }

    /// Typed handle referencing a [`GroupDecl`] in [`StepGraph::groups`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct GroupId(pub u32);
    impl GroupId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Typed configurator for a bare CUDA kernel [`LaunchSpec`] appended via [`OpBuilder::kernel`].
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

    /// One conditional or unconditional GPU action inside an [`OpDecl`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaunchSpec {
        pub when: Option<WhenRange>,
        pub action: LaunchAction,
    }
    impl LaunchSpec {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn with_when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
    }

    /// Typed index referencing a [`LocalTempDecl`] inside an [`OpDecl`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct LocalIdx(pub u16);
    impl LocalIdx {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Op-local temporary buffer declaration unified into the shared workspace arena during planning.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LocalTempDecl {
        pub name: String,
        pub dtype: DType,
        pub shape: Vec<DimExpr>,
    }

    /// Content-addressed GPU kernel binary artifact declaration.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ModuleDecl {
        pub name: String,
        pub sha256: String,
        pub source: String,
        pub kind: ModuleKind,
        pub target_sm: String,
    }

    /// Typed handle referencing a [`ModuleDecl`] in [`StepGraph::modules`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct ModuleId(pub u32);
    impl ModuleId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Fluent builder for constructing a self-contained [`OpDecl`].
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
        /// Appends a pre-built [`LaunchSpec`].
        pub fn launch(&mut self, spec: LaunchSpec);
    }

    /// Self-contained reusable op separating formal interface (`params`) from replaceable
    /// implementation (`locals` + `launches`).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpDecl {
        pub name: String,
        pub params: Vec<OpParam>,
        pub locals: Vec<LocalTempDecl>,
        pub launches: Vec<LaunchSpec>,
    }

    /// Typed handle referencing an [`OpDecl`] in [`StepGraph::ops`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct OpId(pub u32);
    impl OpId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Formal parameter in an [`OpDecl`] interface.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpParam {
        pub name: String,
        pub kind: ParamKind,
        pub access: Access,
    }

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

    /// Typed index referencing an [`OpParam`] inside an [`OpDecl`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct ParamIdx(pub u16);
    impl ParamIdx {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }
    impl Add<u64> for ParamIdx { type Output = DimExpr; }
    impl Mul<u64> for ParamIdx { type Output = DimExpr; }

    /// Fluent builder for constructing a [`ProgramDecl`]'s call DAG.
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

    /// Ordered sequence of op calls with explicit concurrency lanes and typed `CallId` dependencies.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProgramDecl {
        pub name: String,
        pub kind: ProgramKind,
        pub calls: Vec<CallDecl>,
    }

    /// Typed handle referencing a [`ProgramDecl`] in [`StepGraph::programs`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct ProgramId(pub u32);
    impl ProgramId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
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

    /// Persistent fixed-address dynamic state pool declaration referenced by kernels.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StateDecl {
        pub name: String,
        pub kind: StateKind,
        pub export: bool,
        pub shard: Option<StateShardDecl>,
    }

    /// Typed handle referencing a [`StateDecl`] in [`StepGraph::states`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct StateId(pub u32);
    impl StateId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }

    /// Ergonomic typed-ID builder for assembling [`StepGraph`] objects programmatically.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct StepBuilder { /* opaque */ }
    impl StepBuilder {
        /// Creates an empty [`StepBuilder`].
        pub fn new() -> Self;
        /// Declares a dynamic runtime scalar dimension with upper bound `max` and returns its [`VarId`].
        pub fn var(&mut self, name: impl Into<String>, max: u64) -> VarId;
        /// Declares an SPMD topology rank group and returns its [`GroupId`].
        pub fn group(&mut self, name: impl Into<String>, size: u32) -> GroupId;
        /// Declares a typed GPU/host buffer and returns its [`BufId`].
        pub fn buffer(&mut self, name: impl Into<String>, kind: BufferKind, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares an exported (`export = true`) GPU buffer and returns its [`BufId`].
        pub fn exported_buffer(&mut self, name: impl Into<String>, kind: BufferKind, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a read-only `Io(In)` step input buffer.
        pub fn input(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a write-only `Io(Out)` step output buffer.
        pub fn output(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a read-write `Io(InOut)` step buffer.
        pub fn inout(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares an externally loaded resident `Weight` buffer with static shape.
        pub fn weight(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a GPU-derived resident `Weight` buffer initialized by a `ProgramKind::Init` program.
        pub fn weight_derived(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a load-time temporary `Staging` checkpoint buffer (readable only in `Init`).
        pub fn staging(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a step-local `Workspace` scratch buffer eligible for shared-arena reuse.
        pub fn workspace(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = impl Into<DimExpr>>) -> BufId;
        /// Declares a persistent cross-step `Carry` buffer with static shape.
        pub fn carry(&mut self, name: impl Into<String>, dtype: DType, shape: impl IntoIterator<Item = u64>) -> BufId;
        /// Declares a read-only multi-GPU `Peer` base-address table (`u64[group.size]`).
        pub fn peer_table(&mut self, name: impl Into<String>, group: GroupId) -> BufId;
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
    pub struct StepGraph {
        pub vars: Vec<VarDecl>,
        pub groups: Vec<GroupDecl>,
        pub buffers: Vec<BufferDecl>,
        pub states: Vec<StateDecl>,
        pub modules: Vec<ModuleDecl>,
        pub ops: Vec<OpDecl>,
        pub programs: Vec<ProgramDecl>,
    }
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
        /// Borrows a [`VarDecl`] by [`VarId`].
        pub fn var(&self, id: VarId) -> Option<&VarDecl>;
        /// Borrows a [`GroupDecl`] by [`GroupId`].
        pub fn group(&self, id: GroupId) -> Option<&GroupDecl>;
        /// Borrows a [`BufferDecl`] by [`BufId`].
        pub fn buf(&self, id: BufId) -> Option<&BufferDecl>;
        /// Borrows a [`StateDecl`] by [`StateId`].
        pub fn state(&self, id: StateId) -> Option<&StateDecl>;
        /// Borrows a [`ModuleDecl`] by [`ModuleId`].
        pub fn module(&self, id: ModuleId) -> Option<&ModuleDecl>;
        /// Borrows an [`OpDecl`] by [`OpId`].
        pub fn op(&self, id: OpId) -> Option<&OpDecl>;
        /// Borrows a [`ProgramDecl`] by [`ProgramId`].
        pub fn program(&self, id: ProgramId) -> Option<&ProgramDecl>;
        /// Computes the merged physical frame stride in bytes across all declared
        /// [`StateKind::Paged`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
        /// when no paged state is declared.
        pub fn paged_frame_bytes(&self) -> Result<Option<u64>, Diagnostic>;
        /// Computes the merged physical frame stride in bytes across all declared
        /// [`StateKind::PerSeq`] states (128 B plane alignment, 4096 B frame alignment), or `Ok(None)`
        /// when no per-sequence state is declared.
        pub fn per_seq_frame_bytes(&self) -> Result<Option<u64>, Diagnostic>;
    }

    /// Declarative 128-byte TMA tensor map encoded at load time via `cuTensorMapEncodeTiled`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TensorMapDecl {
        pub base: OpResource,
        pub dtype: DType,
        pub dims: Vec<u64>,
        pub box_dims: Vec<u32>,
        pub strides: Vec<u64>,
        pub swizzle: SwizzleMode,
    }

    /// Caller-supplied runtime scalar dimension with static upper bound `max >= 1`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VarDecl {
        pub name: String,
        pub max: u64,
    }

    /// Typed handle referencing a [`VarDecl`] in [`StepGraph::vars`].
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize, Send, Sync
    pub struct VarId(pub u32);
    impl VarId {
        /// Returns the dense zero-based index backing this handle.
        pub const fn index(self) -> usize;
    }
    impl Add<u64> for VarId { type Output = DimExpr; }
    impl Mul<u64> for VarId { type Output = DimExpr; }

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

    /// Inclusive runtime dimension interval selecting a launch specialization (`min <= param <= max`).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenRange {
        pub param: ParamIdx,
        pub min: u64,
        pub max: u64,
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

    /// Orthogonal lifecycle and ownership kind of a declared GPU/host buffer.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum BufferKind {
        Io(Access),
        Weight {
            origin: WeightOrigin,
        },
        Staging,
        Workspace,
        Carry,
        Peer {
            group: GroupId,
        },
    }

    /// Actual argument bound to an op formal parameter at a program call site.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CallArg {
        Buffer {
            buf: BufId,
            byte_offset: DimExpr,
        },
        State {
            state: StateId,
            byte_offset: DimExpr,
        },
        Dim(DimExpr),
        Const(ScalarConst),
    }
    impl CallArg {
        /// Zero-offset buffer argument.
        pub const fn buf(buf: BufId) -> Self;
        /// Zero-offset state argument.
        pub const fn state(state: StateId) -> Self;
    }

    /// Built-in cross-GPU collective operation executed via NCCL on `lane == 0`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum CollectiveOp {
        AllReduce,
        AllGather,
        ReduceScatter,
        AllToAll,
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
        /// Returns `true` when this expression contains neither `Var` nor `Param` references.
        pub fn is_const(&self) -> bool;
        /// Collects all graph-level `VarId` references in this expression.
        pub fn collect_vars(&self, out: &mut BTreeSet<VarId>);
        /// Collects all op-local `ParamIdx` references in this expression.
        pub fn collect_params(&self, out: &mut BTreeSet<ParamIdx>);
        /// Substitutes every `DimExpr::Param(idx)` with its call-site `DimExpr`.
        pub fn substitute_params(&self, bindings: &[Option<&DimExpr>]) -> Result<DimExpr, DimExprError>;
        /// Evaluates a graph-scoped expression against dense runtime variable values indexed by `VarId`.
        pub fn eval_vars(&self, var_vals: &[u64]) -> Result<u64, DimExprError>;
        /// Evaluates the exact static upper bound using each variable's declared `max`.
        pub fn max_bound(&self, vars: &[VarDecl]) -> Result<u64, DimExprError>;
        /// Evaluates the exact static lower bound using `1` for every declared runtime variable.
        pub fn min_bound(&self, vars: &[VarDecl]) -> Result<u64, DimExprError>;
    }
    impl From<ParamIdx> for DimExpr {}
    impl From<VarId> for DimExpr {}
    impl From<u64> for DimExpr {}
    impl Add for DimExpr { type Output = DimExpr; }
    impl Add<u64> for DimExpr { type Output = DimExpr; }
    impl Mul for DimExpr { type Output = DimExpr; }
    impl Mul<u64> for DimExpr { type Output = DimExpr; }

    /// Structured error returned when evaluating a [`DimExpr`] or computing its static bounds.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum DimExprError {
        UnboundVar {
            id: VarId,
        },
        UnboundParam {
            idx: ParamIdx,
        },
        IllegalScope {
            detail: String,
        },
        DivisionByZero,
        MulOverflow {
            lhs: u64,
            rhs: u64,
        },
        AddOverflow {
            lhs: u64,
            rhs: u64,
        },
    }

    /// Explicit runtime blame categories across all `makos` crates.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ErrorCategory {
        Verify,
        KernelArtifact,
        WeightArtifact,
        CallerApi,
        CudaDriver,
    }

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

    /// Typed GPU execution action eliminating invalid field combinations at compile time.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum LaunchAction {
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
        },
        Collective {
            op: CollectiveOp,
            group: GroupId,
            src: ResourceSlice,
            dst: ResourceSlice,
            count: DimExpr,
        },
    }

    /// Binary format of an offline-compiled device module artifact.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ModuleKind {
        Cubin,
        NvFatbin,
    }

    /// Resource handle inside an [`OpDecl`] (either a formal parameter or an op-local temporary).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum OpResource {
        Param(ParamIdx),
        Local(LocalIdx),
    }

    /// Type category of an op formal parameter.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ParamKind {
        Buffer {
            dtype: DType,
        },
        State,
        Dim,
        Const {
            dtype: DType,
        },
    }

    /// Execution phase of a declared program.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ProgramKind {
        Init,
        Step {
            graph_capture: bool,
        },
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
        /// Encodes the raw little-endian bytes of this constant into `out` (returning bytes written).
        pub fn write_le_bytes(self, out: &mut [u8; 8]) -> usize;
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

    /// Initialization origin of a resident `BufferKind::Weight` buffer.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum WeightOrigin {
        External,
        Derived,
    }

    /// Physical frame stride alignment for persistent state arenas (4096 B).
    pub const STATE_FRAME_ALIGNMENT_BYTES: u64 = 4_096u64;

    /// Plane byte alignment inside a merged persistent state frame (128 B).
    pub const STATE_PLANE_ALIGNMENT_BYTES: u64 = 128u64;

    /// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
    pub fn sha256_hex(bytes: &[u8]) -> String;

    /// Runs exhaustive single-pass static verification over `graph`, collecting every error
    /// rather than stopping at the first failure.
    pub fn verify(graph: StepGraph) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Statically verifies that `candidate` preserves all hot-swap (`swap_graph`) compatibility
    /// invariants relative to `base`: identical topology groups, dynamic states, resident
    /// `Weight`/`Staging`/`Carry` buffers, and `Init` programs (with their invoked ops and modules).
    pub fn verify_swap_graph_compatible(base: &StepGraph, candidate: &StepGraph) -> Result<(), VerifyErrors>;
}

/// Declarative checkpoint weight bindings, SPMD rank sharding, and safetensors utilities.
pub mod weights {
    /// Per-rank group assignment for SPMD weight sharding (`WeightShard` and `WeightBind::ByGroup`).
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct RankAssignment { /* opaque */ }
    impl RankAssignment {
        /// Creates an empty single-device assignment (every group defaults to rank 0 of 1).
        pub fn single_gpu() -> Self;
        /// Assigns `(rank, world_size)` for topology `group`.
        pub fn with_group(self, group: impl Into<String>, rank: u32, world_size: u32) -> Result<Self, Diagnostic>;
        /// Resolves `(rank, world_size)` for `group`.
        pub fn resolve(&self, group: &str) -> Result<(u32, u32), Diagnostic>;
        /// Validates this rank assignment against a `StepGraph`'s declared [`GroupDecl`] slice.
        pub fn for_groups(&self, groups: &[GroupDecl]) -> Result<Self, Diagnostic>;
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
        /// Statically validates that `self` covers every `Weight { origin: External }` and `Staging`
        /// buffer in `verified`, rejects bindings on non-checkpoint buffers, and validates every
        /// recursive `WeightBind` node against `verified.graph().groups`.
        pub fn validate_against_graph(&self, verified: &VerifiedStepGraph) -> Result<(), VerifyErrors>;
    }

    /// Group-sharded slice rule attached to a bound checkpoint weight tensor.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightShard {
        pub group: String,
        pub axis: ShardAxis,
    }

    /// Sharding axis for a bound checkpoint weight tensor.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ShardAxis {
        Row,
        Col,
    }

    /// Declarative checkpoint weight binding syntax supporting both single-GPU and multi-GPU loaders.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum WeightBind {
        Tensor {
            source_name: String,
            shard: Option<WeightShard>,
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
        /// Direct binding of a single checkpoint tensor sharded across topology `group`.
        pub fn tensor_sharded(source_name: impl Into<String>, group: impl Into<String>, axis: ShardAxis) -> Self;
        /// Concatenates multiple checkpoint tensor bindings along `axis`.
        pub fn concat(axis: u32, sources: Vec<WeightBind>) -> Self;
    }

    /// Writes a deterministic `.safetensors` file to `path` (used by tests and fixture generators).
    pub fn write_safetensors(path: impl AsRef<Path>, tensors: &BTreeMap<String, (DType, Vec<u64>, Vec<u8>)>) -> Result<(), Diagnostic>;
}

/// Model-package contract, serving-role bindings, step batch I/O, and tokenizer hooks.
pub mod model {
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

    /// Semantic output buffer role projected by the model-agnostic serving/CLI driver.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum OutputRole {
        Logits,
        SampledTokens,
        Logprobs,
        Custom(String),
    }

    /// Permanently reserved slot index used by kernels for invalid or padded rows.
    pub const NULL_SLOT_ID: u32 = 0u32;

    /// Packs per-sequence page tables into a contiguous `[seqs, max_pages_per_seq]` buffer,
    /// zero-padding shorter tables and truncating tables exceeding `max_pages_per_seq`.
    pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32>;
}

/// Pure-CPU Sans-IO scheduling and persistent-cache policy contract (`Scheduler<B: ExecutionBackend>`).
pub mod policy {
    /// Pure mechanism backend inverted beneath generic [`Scheduler`] implementations.
    pub trait ExecutionBackend {
        type Lease: StateLease;
        type Checkpoint: StateCheckpoint;
        /// Static model, pool, and bucketing metadata.
        fn info(&self) -> &BackendInfo;
        /// Read-only snapshot of current pool occupancy, free capacity, and cached cold pages.
        fn pool_stats(&self, active_leases: &[&Self::Lease]) -> BackendPoolStats;
        /// Metadata-only local tier probe for the longest contiguous cached prefix of
        /// `prompt_tokens[..max_tokens.min(prompt_tokens.len())]`.
        fn probe_prefix(&self, prompt_tokens: &[u32], max_tokens: usize) -> PrefixProbe;
        /// Advances retired stream fences and asynchronous cache completions.
        fn poll_cache(&mut self) -> Result<(), FatalEngineError>;
        /// Evicts cold unpinned cached pages/slots to reclaim capacity, returning the count freed.
        fn evict_cold(&mut self, target_pages: usize, target_slots: usize) -> Result<usize, FatalEngineError>;
        /// Allocates a fresh writable lease with capacity for `capacity_tokens` tokens.
        fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError>;
        /// Hydrates the longest cached prefix up to `max_hydrate_tokens` into a writable lease with
        /// total capacity `capacity_tokens`, returning `(lease, hydrated_tokens)`.
        fn hydrate_prefix(&mut self, prompt_tokens: &[u32], max_hydrate_tokens: usize, capacity_tokens: usize) -> Result<(Self::Lease, usize), PoolError>;
        /// Extends an existing lease so it holds capacity for at least `new_capacity_tokens` tokens.
        fn grow_lease(&mut self, lease: &mut Self::Lease, new_capacity_tokens: usize) -> Result<(), PoolError>;
        /// Forks a writable child lease sharing `src`'s prefix up to `prefix_tokens` with capacity
        /// `new_capacity_tokens`.
        fn fork_lease(&mut self, src: &mut Self::Lease, prefix_tokens: usize, new_capacity_tokens: usize) -> Result<Self::Lease, PoolError>;
        /// Seals newly completed full pages on `lease` into the prefix cache, returning sealed count.
        fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError>;
        /// Captures an immutable checkpoint of `lease` at `token_len` (must match `lease.filled_len()`).
        fn checkpoint_lease(&mut self, lease: &mut Self::Lease, token_len: usize) -> Result<Self::Checkpoint, PoolError>;
        /// Releases an owned lease back to the backend, optionally sealing completed full pages first
        /// and recording all required compute-stream read fences before drop.
        fn release_lease(&mut self, lease: Self::Lease, seal_before_release: bool) -> Result<(), FatalEngineError>;
        /// Executes one forward + sampling step across `items` and records any configured step trace.
        fn execute_step(&mut self, items: &[StepItem<'_, Self::Lease>]) -> Result<StepExecOutput, FatalEngineError>;
        /// Polls for updated raw `params.toml` text at a step boundary (schema owned by each scheduler).
        fn poll_params_toml(&mut self) -> Option<String>;
    }

    /// Single token-level scheduler interface exposed to frontends and CLIs (pure host, zero CUDA).
    pub trait Scheduler {
        /// Advertised engine capabilities for upfront request validation.
        fn capabilities(&self) -> Capabilities;
        /// Accepts ownership of a newly submitted request without performing blocking admission.
        fn submit(&mut self, req: QueuedRequest);
        /// Advances the engine by one logical step, recording all lifecycle transitions in `ledger`.
        fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError>;
        /// Reports current queue depth, active batch size, and cache counters.
        fn metrics(&self) -> SchedulerMetrics;
        /// Returns `true` when the scheduler has queued requests blocked solely on asynchronous
        /// backend work (such as draining GPU stream fences / quarantined state slots) while
        /// `metrics().active == 0`, signaling event-driven loops to re-poll rather than sleep forever.
        fn has_pending_backend_work(&self) -> bool;
    }

    /// Lifetime-free generic scheduler factory utilizing GATs to construct any `S<B: ExecutionBackend>`
    /// over stack-scoped live GPU backends or pure-CPU simulation backends.
    pub trait SchedulerFactory: Send + 'static {
        type Scheduler<B: ExecutionBackend>: Scheduler;
        /// Builds a scheduler instance over `backend`, failing cleanly on invalid startup parameters.
        fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic>;
    }

    /// Safe logical view over a backend-owned immutable frozen prefix checkpoint.
    pub trait StateCheckpoint: Clone + Debug {
        /// Exact logical token length captured by this checkpoint.
        fn token_len(&self) -> usize;
        /// Number of completely filled frozen pages captured by this checkpoint.
        fn full_pages(&self) -> usize;
        /// Total number of frozen pages pinned by this checkpoint.
        fn total_pages(&self) -> usize;
        /// Returns `true` once every page and optional per-sequence slot in this checkpoint has
        /// retired its write fence and entered the published cache catalog.
        fn is_published(&self) -> bool;
        /// Returns `true` when this checkpoint captures a per-sequence recurrent state slot.
        fn has_slot(&self) -> bool;
    }

    /// Safe logical view and monotonic token cursor over a backend-owned active state lease.
    pub trait StateLease: Debug {
        /// Logical token count already populated in this sequence.
        fn filled_len(&self) -> usize;
        /// Number of immutable prefix pages shared at the front of this lease.
        fn shared_pages(&self) -> usize;
        /// Number of tokens covered by immutable shared prefix pages.
        fn frozen_tokens(&self) -> usize;
        /// Total physical pages currently mapped by this lease (shared + writable).
        fn capacity_pages(&self) -> usize;
        /// Total logical token capacity currently leased.
        fn capacity_tokens(&self) -> usize;
        /// Returns `true` when this lease belongs to an unpaged per-sequence-only pool.
        fn is_unpaged(&self) -> bool;
        /// Tokens per physical page.
        fn tokens_per_page(&self) -> u32;
        /// Monotonically appends newly computed token IDs after a forward step completes.
        fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError>;
    }

    /// Shared atomic cancellation handle flipped by the frontend on client disconnect.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct AbortFlag { /* opaque */ }
    impl AbortFlag {
        /// Creates an initially non-aborted flag.
        pub fn new() -> Self;
        /// Signals cancellation to the scheduler (safe from any thread) and triggers any
        /// attached scheduler wake callback immediately.
        pub fn abort(&self);
        /// Returns `true` if cancellation has been requested.
        pub fn is_aborted(&self) -> bool;
    }

    /// Static model and execution-backend metadata exposed to a [`Scheduler`] from step 0.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct BackendInfo {
        pub capabilities: Capabilities,
        pub state_specs: Vec<StateSpec>,
        pub primary_tpp: Option<usize>,
        pub has_per_seq: bool,
        pub cache_enabled: bool,
        pub cache_tenant_id: Option<String>,
        pub max_batch_tokens: usize,
        pub max_batch_seqs: usize,
        pub graph_buckets: Vec<usize>,
        pub eos_token_ids: BTreeSet<u32>,
    }
    impl BackendInfo {
        /// Returns `true` when `tenant_id` is eligible for prefix cache hydration and sealing.
        pub fn is_cache_eligible(&self, tenant_id: &TenantId) -> bool;
    }

    /// State-pool capacity snapshot with permanently reserved padding leases and `NULL_SLOT_ID`
    /// already excluded from `total_pages` and `total_slots`.
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BackendPoolStats {
        pub total_pages: usize,
        pub free_pages: usize,
        pub cached_pages: usize,
        pub total_slots: usize,
        pub free_slots: usize,
        pub quarantined_slots: usize,
    }

    /// Step-boundary hot-reloadable scheduling and cache tuning parameters for [`BaselineScheduler`].
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BaselineParams {
        pub max_batch_tokens: usize,
        pub max_batch_seqs: usize,
        pub max_prompt_chunk_tokens: usize,
        pub max_queue_depth: usize,
        pub prioritize_generating: bool,
        pub min_prefix_cache_tokens: usize,
        pub fetch_vs_recompute_ratio: f64,
        pub max_waiting_steps_before_boost: u64,
        pub per_tenant_max_active: usize,
        pub evict_batch_pages: usize,
    }
    impl BaselineParams {
        /// Parses `params.toml` strictly (rejecting unknown fields) and validates all numeric bounds.
        pub fn from_toml_str(raw: &str, subject: &str) -> Result<Self, Diagnostic>;
        /// Validates parameter ranges so invalid hot-reloaded configs are rejected atomically.
        pub fn validate(&self, subject: &str) -> Result<(), Diagnostic>;
    }

    /// Reference continuous-batching [`Scheduler`] generic over any [`ExecutionBackend`].
    // traits: Send, Sync
    pub struct BaselineScheduler<B: ExecutionBackend> { /* opaque */ }
    impl<B: ExecutionBackend> BaselineScheduler<B> {
        /// Constructs a [`BaselineScheduler`] over `backend` with validated `params`.
        pub fn new(backend: B, params: BaselineParams) -> Result<Self, Diagnostic>;
        /// Returns the currently active [`BaselineParams`].
        pub fn params(&self) -> &BaselineParams;
        /// Atomically parses, validates, and replaces active parameters from raw TOML text.
        pub fn reload_params_toml(&mut self, raw: &str) -> Result<(), Diagnostic>;
        /// Returns the most recent hot-reload diagnostic error, if a step-boundary reload failed.
        pub fn last_reload_error(&self) -> Option<&Diagnostic>;
        /// Measured or simulated duration of the previous forward step in microseconds.
        pub fn last_step_us(&self) -> u64;
        /// Borrows the underlying [`ExecutionBackend`].
        pub fn backend(&self) -> &B;
    }
    impl<B: ExecutionBackend> Scheduler for BaselineScheduler<B> {}

    /// [`SchedulerFactory`] constructing a [`BaselineScheduler`] configured with [`BaselineParams`].
    // traits: Clone, Debug, Default, Send, Sync
    pub struct BaselineSchedulerFactory {
        pub params: BaselineParams,
    }
    impl BaselineSchedulerFactory {
        /// Creates a factory with validated [`BaselineParams`].
        pub fn new(params: BaselineParams) -> Result<Self, Diagnostic>;
        /// Creates a factory with default conservative [`BaselineParams`].
        pub fn with_defaults() -> Self;
    }
    impl SchedulerFactory for BaselineSchedulerFactory { type Scheduler<B: ExecutionBackend> = BaselineScheduler<B>; }

    /// Unrecoverable engine error triggering deterministic settlement of all live requests.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FatalEngineError {
        pub category: ErrorCategory,
        pub message: String,
    }
    impl FatalEngineError {
        /// Creates a fatal engine error with explicit blame attribution.
        pub fn new(category: ErrorCategory, message: impl Into<String>) -> Self;
    }
    impl From<Diagnostic> for FatalEngineError {}
    impl From<LedgerError> for FatalEngineError {}

    /// Error raised when a scheduler attempts an out-of-order lifecycle transition on [`RequestLedger`].
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    pub struct LedgerError {
        pub request_id: RequestId,
        pub expected: &'static str,
        pub actual: &'static str,
        pub detail: String,
    }

    /// Per-page prefix cache residency probe result preserving each page's hottest storage tier.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PrefixProbe {
        pub hit_pages: usize,
        pub hit_tokens: usize,
        pub page_tiers: Vec<PageTier>,
    }

    /// Tokenized inference request submitted across the northbound contract boundary.
    // traits: Clone, Debug, Send, Sync
    pub struct QueuedRequest {
        pub id: RequestId,
        pub tenant_id: TenantId,
        pub prompt_tokens: Vec<u32>,
        pub max_tokens: usize,
        pub history: History,
        pub sampling: SamplingParams,
        pub want_logprobs: bool,
        pub logit_mask: Option<Vec<u8>>,
        pub abort: AbortFlag,
    }

    /// Monotonic unique request identifier assigned by the frontend or driver.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub struct RequestId(pub u64);

    /// Single-writer lifecycle ledger guaranteeing every request follows:
    /// `Submitted -> (Admitted + 0..N tokens + Finished | Cancelled) | Rejected | Cancelled`.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct RequestLedger { /* opaque */ }
    impl RequestLedger {
        /// Creates an empty ledger.
        pub fn new() -> Self;
        /// Number of currently non-terminal requests tracked by the ledger.
        pub fn live_count(&self) -> usize;
        /// Registers a newly submitted request before passing it to the scheduler.
        pub fn register(&mut self, id: RequestId) -> Result<(), LedgerError>;
        /// Transitions a `Submitted` request to `Admitted`.
        pub fn admit(&mut self, id: RequestId) -> Result<(), LedgerError>;
        /// Appends one emitted token to an `Admitted` request in the current step batch.
        pub fn emit_token(&mut self, id: RequestId, token: TokenOutput) -> Result<(), LedgerError>;
        /// Completes an `Admitted` request with `reason` and closes its lifecycle.
        pub fn finish(&mut self, id: RequestId, reason: FinishReason) -> Result<(), LedgerError>;
        /// Directly rejects a `Submitted` (not yet admitted) request with `reason`.
        pub fn reject(&mut self, id: RequestId, reason: RejectReason) -> Result<(), LedgerError>;
        /// Silently cancels a `Submitted` or `Admitted` request after client abort.
        pub fn cancel(&mut self, id: RequestId) -> Result<(), LedgerError>;
        /// Flushes all coalesced per-request updates for `step` into a batched [`StepOutputs`].
        pub fn flush_step(&mut self, step: u64, metrics: SchedulerMetrics) -> StepOutputs;
        /// Deterministically settles every remaining non-terminal request with an engine error so
        /// no client can ever hang if the scheduler thread terminates abnormally.
        pub fn settle_fatal(&mut self, step: u64, fatal: &FatalEngineError, metrics: SchedulerMetrics) -> StepOutputs;
    }

    /// Coalesced per-step delta for a single touched request.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RequestUpdate {
        pub id: RequestId,
        pub admitted: bool,
        pub tokens: Vec<TokenOutput>,
        pub terminal: Option<TerminalState>,
    }

    /// Logical scheduler counters exported on every step for routing and graceful shutdown.
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SchedulerMetrics {
        pub logical_step: u64,
        pub queued: usize,
        pub active: usize,
        pub finished_total: u64,
        pub rejected_total: u64,
        pub aborted_total: u64,
        pub active_pages: usize,
        pub cached_pages: usize,
    }

    /// Execution result of one forward + sampling step.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct StepExecOutput {
        pub sampled_tokens: Vec<Option<TokenOutput>>,
        pub step_us: u64,
        pub program_name: String,
    }

    /// Single sequence chunk scheduled for one forward step, borrowing its active lease.
    // traits: Send, Sync
    pub struct StepItem<'a, L> {
        pub id: RequestId,
        pub lease: &'a L,
        pub chunk_tokens: &'a [u32],
        pub start_pos: usize,
        pub produces_output: bool,
        pub sampling: SamplingParams,
        pub generated_so_far: usize,
    }

    /// Batched outputs emitted once per scheduler step toward the frontend demultiplexer.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepOutputs {
        pub step: u64,
        pub updates: Vec<RequestUpdate>,
        pub metrics: SchedulerMetrics,
    }

    /// Multi-tenant isolation identifier forwarded to state-pool key derivation.
    // traits: Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub struct TenantId(pub String);

    /// Single emitted token and optional log-probability.
    // traits: Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TokenOutput {
        pub token_id: u32,
        pub logprob: Option<f32>,
    }

    /// Explicit capacity denial reasons returned by allocation primitives.
    // traits: Clone, Copy, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum Denied {
        Busy {
            needed_pages: usize,
            free_pages: usize,
            needed_slots: usize,
            free_slots: usize,
            quarantined_slots: usize,
        },
        ExceedsPool {
            requested_pages: usize,
            total_pages: usize,
            needed_slots: usize,
            usable_slots: usize,
        },
    }

    /// Reason an admitted request reached completion.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum FinishReason {
        Stop,
        Length,
        EngineError(String),
    }

    /// Storage tier where a cached prefix page currently resides (ordered hottest-first).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum PageTier {
        HotGpu,
        HostDram,
        LocalNvme,
        Remote,
    }

    /// Errors surfaced by persistent state pool allocation, lease operations, and key derivation.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum PoolError {
        InvalidConfig {
            detail: String,
        },
        InvalidSpec {
            name: String,
            detail: String,
        },
        InvalidShard {
            detail: String,
        },
        Denied(Denied),
        PoolMismatch {
            expected_pool: u64,
            actual_pool: u64,
        },
        FrozenPosition {
            pos: usize,
            frozen_tokens: usize,
        },
        OutOfBounds {
            pos: usize,
            capacity_tokens: usize,
        },
        InvalidLength {
            detail: String,
        },
        PerSeqTruncationForbidden {
            requested_len: usize,
            exact_len: usize,
        },
        CacheBridge {
            detail: String,
        },
    }
    impl From<Denied> for PoolError {}

    /// Explicit rejection reason returned before admission without blocking HTTP intake.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum RejectReason {
        EmptyPrompt,
        ContextLength {
            requested_tokens: usize,
            max_context_tokens: usize,
        },
        QueueFull,
        UnsupportedSampling,
        InvalidSamplingParams {
            detail: String,
        },
        UnsupportedLogprobs,
        UnsupportedLogitMask,
        InvalidBoundary {
            boundary: usize,
            prompt_tokens: usize,
        },
    }

    /// Opaque persistent state specification registered by a model package.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum StateSpec {
        Paged {
            name: String,
            bytes_per_token: u64,
            tokens_per_page: u32,
        },
        PerSeq {
            name: String,
            bytes_per_seq: u64,
        },
    }
    impl StateSpec {
        /// Returns the declared state identifier.
        pub fn name(&self) -> &str;
        /// Validates that dimensions are non-zero and do not overflow 64-bit byte counts.
        pub fn validate(&self) -> Result<(), PoolError>;
        /// Returns bytes per page for [`StateSpec::Paged`], or `None` for non-paged states.
        pub fn bytes_per_page(&self) -> Result<Option<u64>, PoolError>;
        /// Returns the unit payload byte size (one page for `Paged`, or one slot for `PerSeq`).
        pub fn unit_bytes(&self) -> Result<u64, PoolError>;
    }

    /// Terminal disposition for a request inside a [`RequestUpdate`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum TerminalState {
        Finished(FinishReason),
        Rejected(RejectReason),
        Aborted,
    }

    /// Computes aligned full-page token lengths where a `PerSeq` recurrent-state checkpoint should be
    /// captured for a prompt, honoring explicit [`History::Boundary`] turn positions and skipping
    /// positions already covered by `hydrated_tokens`.
    pub fn plan_per_seq_snapshot_targets(history: &History, prompt_len: usize, hydrated_tokens: usize, tokens_per_page: usize) -> BTreeSet<usize>;
}

/// Standalone CLI runner entrypoints and runtime bundle configuration (`feature = "cli"`).
#[cfg(feature = "cli")]
pub mod app {
    /// Complete standalone model runtime configuration shared across online serving and CLI drivers.
    // traits: Send, Sync
    #[non_exhaustive]
    pub struct ModelRuntimeBundle {
        pub package: Box<dyn ModelPackage>,
        pub vocab_size: usize,
        pub eos_token_ids: Vec<u32>,
        pub weights_path: PathBuf,
        pub artifact_roots: Vec<PathBuf>,
        pub layout_tag: String,
        pub max_batch_tokens: usize,
        pub max_batch_seqs: usize,
        pub kv_pool_pages: u32,
        pub per_seq_slots: u32,
        pub state_dtypes: BTreeMap<String, DType>,
        pub device_ordinal: i32,
    }
    impl ModelRuntimeBundle {
        /// Creates a runtime bundle with conservative defaults for `package`, `weights_path`, and
        /// `vocab_size`.
        pub fn new(package: Box<dyn ModelPackage>, weights_path: impl Into<PathBuf>, vocab_size: usize) -> Self;
        /// Configures natural end-of-sequence token IDs stopping generation.
        pub fn with_eos_token_ids(self, eos_token_ids: Vec<u32>) -> Self;
        /// Configures search roots for `.cubin` / `.nv_fatbin` kernel binaries.
        pub fn with_artifact_roots(self, artifact_roots: Vec<PathBuf>) -> Self;
        /// Sets the cache layout fingerprint tag isolating keys across model precisions.
        pub fn with_layout_tag(self, layout_tag: impl Into<String>) -> Self;
        /// Configures per-step batch limits `(max_batch_tokens, max_batch_seqs)`.
        pub fn with_batch_limits(self, max_batch_tokens: usize, max_batch_seqs: usize) -> Self;
        /// Configures physical pool capacities `(kv_pool_pages, per_seq_slots)`.
        pub fn with_state_capacity(self, kv_pool_pages: u32, per_seq_slots: u32) -> Self;
        /// Sets optional dtype hints for opaque persistent state pools during differential reporting.
        pub fn with_state_dtypes(self, state_dtypes: BTreeMap<String, DType>) -> Self;
        /// Selects the target CUDA device ordinal.
        pub fn with_device(self, device_ordinal: i32) -> Self;
    }

    /// Opaque parsed CLI invocation returned by [`try_parse_cli_env`] and [`try_parse_cli_from`].
    // traits: Clone, Debug, Send, Sync
    pub struct ParsedCli(/* private */);
    impl ParsedCli {
        /// Returns `true` for subcommands that execute without loading model safetensors weights
        /// (`verify`, `workload`, `sandbox`, `sandbox-worker`).
        pub const fn is_weightless(&self) -> bool;
    }

    /// Executes pre-parsed [`ParsedCli`] against `bundle` and `tokenizer`, emits the formatted report
    /// to `stdout` (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`),
    /// or `2` (`INCONCLUSIVE`).
    pub fn run_cli_args(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer, cli: &ParsedCli) -> i32;

    /// Parses OS command-line arguments and executes the selected subcommand against `bundle`
    /// and `tokenizer`, printing the unified report to `stdout` and returning the contract exit code
    /// (`0`/`1`/`2`).
    pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer) -> i32;

    /// Executes any weightless subcommand (`verify`, `workload`, `sandbox`, or hidden
    /// `sandbox-worker`) without opening or materializing model safetensors weights.
    pub fn run_weightless_with_package(package: &dyn ModelPackage, artifact_roots: &[PathBuf], cli: &ParsedCli) -> i32;

    /// Convenience wrapper calling [`try_parse_cli_from`] on `std::env::args_os()`.
    pub fn try_parse_cli_env() -> Result<ParsedCli, i32>;

    /// Parses CLI arguments from an explicit argv iterator without requiring model packages
    /// to depend directly on `clap`.
    pub fn try_parse_cli_from<I, T>(args: I) -> Result<ParsedCli, i32> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone;
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    /// Configuration for chat-template rendering and special EOS tokens.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct ChatTemplateConfig {
        pub template: Option<String>,
        pub bos_token: Option<String>,
        pub eos_token: Option<String>,
        pub eos_token_ids: Vec<u32>,
        pub default_enable_thinking: Option<bool>,
        pub default_sampling: DefaultSampling,
    }

    /// Default sampling hyperparameters optionally loaded from `generation_config.json`.
    // traits: Clone, Copy, Debug, Default, PartialEq, Send, Sync
    pub struct DefaultSampling {
        pub temperature: Option<f32>,
        pub top_p: Option<f32>,
        pub top_k: Option<u32>,
    }

    /// Sliding-window incremental detokenizer that preserves tokenizer spacing context and holds
    /// incomplete multi-byte UTF-8 replacement sequences until subsequent tokens complete them.
    // traits: Send, Sync
    pub struct IncrementalDetokenizer { /* opaque */ }
    impl IncrementalDetokenizer {
        /// Appends one generated token and returns any newly completed UTF-8 text chunk.
        pub fn push(&mut self, token_id: u32) -> Result<String, ServeError>;
        /// Flushes any trailing buffered tokens at end of generation.
        pub fn finish(&mut self) -> Result<String, ServeError>;
        /// Returns all tokens accumulated so far.
        pub fn tokens(&self) -> &[u32];
    }

    /// Output of rendering and tokenizing a chat conversation.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct RenderedChat {
        pub prompt_text: String,
        pub prompt_tokens: Vec<u32>,
        pub history: History,
        pub prompt_starts_reasoning: bool,
    }

    /// Shared CLI flags for `makos ... serve [OPTIONS]`.
    // traits: Clone, Debug, Send, Sync
    pub struct ServeCliArgs {
        pub host: String,
        pub port: u16,
        pub model_id: Option<String>,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: Option<usize>,
        pub max_body_bytes: usize,
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub eager: bool,
        pub disable_sampling: bool,
        pub vericache_dram_frames: u32,
        pub vericache_per_seq_dram_frames: Option<u32>,
        pub vericache_nvme_dir: Option<PathBuf>,
        pub vericache_nvme_frames: u32,
        pub vericache_per_seq_nvme_frames: Option<u32>,
        pub trace_dir: Option<PathBuf>,
        pub policy_params: Option<PathBuf>,
        pub single_token_buckets: Vec<usize>,
    }

    /// Model-package defaults applied when corresponding `serve` CLI flags are omitted.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ServeCliDefaults {
        pub model_id: String,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: usize,
    }
    impl ServeCliDefaults {
        /// Creates defaults for the given public model identifier with a 2048-token default budget.
        pub fn new(model_id: impl Into<String>) -> Self;
    }

    /// Model-agnostic text frontend owning the tokenizer and optional Jinja chat template.
    // traits: Send, Sync
    pub struct TextFrontend { /* opaque */ }
    impl TextFrontend {
        /// Loads `tokenizer.json` and optional `tokenizer_config.json` / `chat_template.jinja` /
        /// `config.json` from `dir`.
        pub fn from_dir(dir: &Path) -> Result<Self, ServeError>;
        /// Constructs a [`TextFrontend`] directly from a HuggingFace `tokenizer.json` payload and
        /// template config without exposing `tokenizers::Tokenizer` across the public SDK boundary.
        pub fn from_tokenizer_json(tokenizer_json: &str, config: ChatTemplateConfig) -> Result<Self, ServeError>;
        /// Default sampling hyperparameters loaded from `generation_config.json` (if any).
        pub fn default_sampling(&self) -> DefaultSampling;
        /// Looks up the numeric token ID for `token`, if present in the tokenizer vocabulary.
        pub fn token_to_id(&self, token: &str) -> Option<u32>;
        /// Returns the set of recognized natural EOS token IDs.
        pub fn eos_token_ids(&self) -> &BTreeSet<u32>;
        /// Returns the set of special token strings declared by the loaded tokenizer.
        pub fn special_tokens(&self) -> &BTreeSet<String>;
        /// Returns `true` if a Jinja chat template is configured.
        pub fn has_chat_template(&self) -> bool;
        /// Encodes `text` into token IDs.
        pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, ServeError>;
        /// Detokenizes a token sequence into UTF-8 text.
        pub fn detokenize(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String, ServeError>;
        /// Creates a stateful UTF-8 safe incremental detokenizer.
        pub fn incremental_detokenizer(&self, skip_special_tokens: bool) -> IncrementalDetokenizer;
        /// Renders a model-agnostic `ChatMessage` conversation through the loaded chat template
        /// and tokenizer.
        pub fn render_contract_chat(&self, messages: &[ChatMessage], add_generation_prompt: bool, compute_turn_boundaries: bool) -> Result<RenderedChat, ServeError>;
    }
    impl ModelTokenizer for TextFrontend {}

    /// Error surfaced by configuration loading, request validation, or backend execution.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum ServeError {
        BadRequest {
            param: Option<String>,
            code: &'static str,
            message: String,
        },
        TooManyRequests {
            message: String,
        },
        ServiceUnavailable {
            message: String,
        },
        Internal {
            message: String,
        },
        Config(String),
    }
    impl ServeError {
        /// Builds a client validation error (HTTP 400).
        pub fn bad_request(param: Option<&str>, code: &'static str, message: impl Into<String>) -> Self;
        /// Builds a startup configuration error.
        pub fn config(message: impl Into<String>) -> Self;
        /// Maps a northbound contract [`RejectReason`] into the corresponding HTTP error.
        pub fn from_reject(reason: RejectReason) -> Self;
    }

    /// Spawns the GPU scheduler thread, starts the multi-threaded Tokio runtime, binds the HTTP
    /// listener, and runs the OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal
    /// engine error.
    pub fn run_serve_cli(bundle: ModelRuntimeBundle, frontend: Arc<TextFrontend>, args: &ServeCliArgs, defaults: &ServeCliDefaults) -> i32;

    /// Spawns the GPU scheduler thread using a custom generic [`SchedulerFactory`], automatically
    /// writes `step_trace.jsonl` and `request_trace.jsonl` when `--trace-dir` is passed, and runs
    /// the OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal engine error.
    pub fn run_serve_cli_with_scheduler<F: SchedulerFactory>(bundle: ModelRuntimeBundle, frontend: Arc<TextFrontend>, args: &ServeCliArgs, defaults: &ServeCliDefaults, scheduler_factory: F) -> i32;

    /// Parses `serve` CLI arguments from an explicit argv iterator (with argv[0] as the command name,
    /// e.g. `&["serve", "--port", "8080"]`) without requiring model packages to depend on `clap`.
    pub fn try_parse_serve_cli_from<I, T>(args: I) -> Result<ServeCliArgs, i32> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone;
}
