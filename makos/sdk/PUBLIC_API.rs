// AUTO-GENERATED PUBLIC INTERFACE HEADER for `makos` (`makos/sdk`) — DO NOT EDIT MANUALLY.
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// This file is a single-file interface reference (analogous to a C/C++ public header)
// listing every public module, struct field, enum variant, trait, constant, and function
// exposed to standalone model packages, with all implementation bodies stripped.

/// Minimal orthogonal single-step GPU command buffer IR, typed-ID builders, static verification,
/// dependency scheduling, and workspace arena planning.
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

    /// Unique key identifying one call-scoped op-local temporary in the shared workspace arena.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub struct CallLocalKey {
        pub program: ProgramId,
        pub call: CallId,
        pub local: LocalIdx,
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

    /// One conditional or unconditional GPU action inside an [`OpDecl`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaunchSpec {
        pub when: Option<WhenRange>,
        pub action: LaunchAction,
    }
    impl LaunchSpec {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn with_when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
        /// Configures dynamic shared memory bytes on a `Kernel` action.
        pub fn with_shared_mem(&mut self, bytes: impl Into<DimExpr>) -> &mut Self;
        /// Configures thread-block cluster dimensions on a `Kernel` action.
        pub fn with_cluster(&mut self, dims: [u32; 3]) -> &mut Self;
        /// Enables or disables Programmatic Dependent Launch (`pdl`) on a `Kernel` action.
        pub fn with_pdl(&mut self, enable: bool) -> &mut Self;
        /// Configures transpose / accumulate flags on a `Gemm` action.
        pub fn with_gemm_flags(&mut self, trans_a_flag: bool, trans_b_flag: bool, accumulate_flag: bool) -> &mut Self;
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
        /// Appends a bare CUDA kernel launch.
        pub fn kernel(&mut self, module: ModuleId, entry: impl Into<String>, grid: [DimExpr; 3], block: [u32; 3], args: Vec<KernelArg>) -> &mut LaunchSpec;
        /// Appends a 1D-grid/1D-block bare CUDA kernel launch (`grid = [gx, 1, 1]`, `block = [bx, 1, 1]`).
        pub fn kernel_1d(&mut self, module: ModuleId, entry: impl Into<String>, grid_x: impl Into<DimExpr>, block_x: u32, args: Vec<KernelArg>) -> &mut LaunchSpec;
        /// Appends a structured cuBLASLt GEMM action (`D = op(A) @ op(B)`).
        pub fn gemm(&mut self, a: ResourceSlice, b: ResourceSlice, d: ResourceSlice, m: impl Into<DimExpr>, n: impl Into<DimExpr>, k: impl Into<DimExpr>) -> &mut LaunchSpec;
        /// Appends a structured cross-GPU collective action (`lane 0` enforced by verifier).
        pub fn collective(&mut self, op: CollectiveOp, group: GroupId, src: ResourceSlice, dst: ResourceSlice, count: impl Into<DimExpr>) -> &mut LaunchSpec;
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

    /// Complete happens-before analysis for a single [`crate::ir::ProgramDecl`]'s call list.
    // traits: Clone, Debug, Send, Sync
    pub struct ScheduleAnalysis { /* opaque */ }
    impl ScheduleAnalysis {
        /// Builds a [`ScheduleAnalysis`] for `calls`, collecting any duplicate `CallId` or invalid /
        /// non-topological `after` edge diagnostics into `errors`.
        pub fn build(prog_subject: &str, calls: &[CallDecl], errors: &mut Vec<Diagnostic>) -> Self;
        /// Builds a [`ScheduleAnalysis`] for an already-verified call slice (ignoring diagnostics).
        pub fn from_verified(calls: &[CallDecl]) -> Self;
        /// Resolves a [`CallId`] to its 0-based position in the program.
        pub fn index_of(&self, id: CallId) -> Option<usize>;
        /// Returns `true` when call at `earlier_idx` transitively happens-before call at `later_idx`.
        pub fn happens_before(&self, earlier_idx: usize, later_idx: usize) -> bool;
        /// Returns `true` when every index in `earlier` strictly happens-before every index in `later`.
        pub fn all_happens_before(&self, earlier: &[usize], later: &[usize]) -> bool;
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

    /// Per-call happens-before vector clock mapping `lane_id -> 1-based latest call index`.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct VectorClock(/* private */);
    impl VectorClock {
        /// Creates an empty vector clock.
        pub fn new() -> Self;
        /// Pointwise-max merges `other` into `self`.
        pub fn merge(&mut self, other: &Self);
        /// Advances `lane` to record 0-based call index `call_idx`.
        pub fn record_call(&mut self, lane: u32, call_idx: usize);
        /// Returns `true` when `(earlier_idx, earlier_lane)` transitively happens-before this clock.
        pub fn happens_after(&self, earlier_idx: usize, earlier_lane: u32) -> bool;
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

    /// Inclusive runtime dimension interval selecting a launch specialization (`min <= param <= max`).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenRange {
        pub param: ParamIdx,
        pub min: u64,
        pub max: u64,
    }

    /// Complete deterministic shared-arena layout for all `BufferKind::Workspace` buffers and
    /// call-scoped `OpDecl.locals` temporaries in a graph.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkspacePlan {
        pub total_arena_bytes: u64,
        pub unshared_total_bytes: u64,
        pub slots: BTreeMap<BufId, WorkspaceSlot>,
        pub local_slots: BTreeMap<CallLocalKey, WorkspaceSlot>,
    }
    impl WorkspacePlan {
        /// Bytes saved by lifetime-based workspace sharing compared to separate allocations.
        pub fn saved_bytes(&self) -> u64;
    }

    /// Packed byte range assigned to one temporary allocation inside the shared workspace arena.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkspaceSlot {
        pub offset_bytes: u64,
        pub size_bytes: u64,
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

    /// Opaque dynamic persistent state pool layout managed by `VeriCache` / `makos-pool`.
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

    /// Byte alignment enforced for every packed workspace slice (satisfies TMA 16B and coalesced 256B loads).
    pub const WORKSPACE_ALIGNMENT_BYTES: u64 = 256u64;

    /// Computes minimal transitive-reduced cross-lane `after` dependency edges (`Vec<CallId>` per call)
    /// given each call's `(CallId, lane)` and required hazard predecessors (`hazard_preds[i]` contains
    /// indices `j < i` that must finish before call `i`).
    pub fn derive_minimal_after(call_ids: &[CallId], lanes: &[u32], hazard_preds: &[Vec<usize>]) -> Vec<Vec<CallId>>;

    /// Computes a deterministic, multi-lane-safe shared-arena [`WorkspacePlan`] for `verified`.
    pub fn plan_workspace_reuse(verified: &VerifiedStepGraph) -> WorkspacePlan;

    /// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
    pub fn sha256_hex(bytes: &[u8]) -> String;

    /// Runs exhaustive single-pass static verification over `graph`, collecting every error
    /// rather than stopping at the first failure.
    pub fn verify(graph: StepGraph) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Statically verifies that `candidate` preserves all `Engine::swap_graph` compatibility
    /// invariants relative to `base`: identical topology groups, dynamic states, resident
    /// `Weight`/`Staging`/`Carry` buffers, and `Init` programs (with their invoked ops and modules).
    pub fn verify_swap_graph_compatible_cpu(base: &StepGraph, candidate: &StepGraph) -> Result<(), VerifyErrors>;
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

/// Composable `StepGraph` optimization passes (`OpPatch`, `GraphPass`, `OptRecipe`) and static
/// `profiles/*.toml` inheritance resolution.
pub mod opt {
    /// Raw `[baselines.<tier>]` entry requiring both a path and a pinned lowercase 64-hex SHA-256.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BaselineSpec {
        pub path: String,
        pub sha256: String,
    }

    /// Specification for fusing contiguous occurrences of `op_sequence` inside `program`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FusePatternSpec {
        pub program: String,
        pub op_sequence: Vec<String>,
        pub fused_op: String,
        pub params: Vec<OpParam>,
        pub arg_bindings: BTreeMap<String, PatternArgBinding>,
        pub patch: OpPatch,
        pub all_occurrences: bool,
    }

    /// One lane assignment rule inside [`GraphPass::ScheduleLanes`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaneRule {
        pub selector: CallSelector,
        pub lane: u32,
    }

    /// Standalone target-bound [`OpPatch`] artifact (for example, `candidate.json` passed to CLI
    /// verification, sandboxing, diffing, or in-situ benchmarking).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpCandidate {
        pub op: String,
        pub patch: OpPatch,
    }

    /// Self-contained operator implementation replacement package.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpPatch {
        pub provenance: PatchProvenance,
        pub modules: Vec<ModuleDecl>,
        pub locals: Vec<LocalTempDecl>,
        pub launches: Vec<LaunchSpec>,
    }

    /// Declarative optimization recipe compiled over a base [`StepGraph`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OptRecipe {
        pub name: String,
        pub description: String,
        pub passes: Vec<GraphPass>,
    }

    /// Reproducibility metadata attached to an [`OpPatch`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PatchProvenance {
        pub kind: ProvenanceKind,
        pub target_sm: String,
        pub repro_cmd: String,
    }

    /// Raw `[gates]` verification policy overrides declared in a profile manifest.
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileGates {
        pub batch_invariant: Option<bool>,
        pub kl_budget: Option<f64>,
    }

    /// Raw `[profile]` header table parsed from a `profiles/*.toml` manifest.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileHeader {
        pub name: String,
        pub kind: ProfileKind,
        pub package: Option<String>,
        pub inherits: Option<String>,
        pub target_sm: Option<String>,
        pub graph: Option<String>,
        pub graph_digest: Option<String>,
    }

    /// Complete deserialized TOML profile manifest before inheritance resolution.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileManifest {
        pub profile: ProfileHeader,
        pub baselines: BTreeMap<BaselineTier, BaselineSpec>,
        pub gates: ProfileGates,
        pub metadata: BTreeMap<String, String>,
    }

    /// Frozen baseline Parquet reference resolved relative to its declaring `reference` profile.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ResolvedBaseline {
        pub path: PathBuf,
        pub sha256: String,
        pub declared_in: PathBuf,
    }

    /// Fully resolved, statically verified profile ready for pure-CPU or GPU CLI consumption.
    // traits: Clone, Debug, Send, Sync
    pub struct ResolvedProfile {
        pub name: String,
        pub kind: ProfileKind,
        pub package: String,
        pub target_sm: String,
        pub source_path: PathBuf,
        pub inheritance_chain: Vec<PathBuf>,
        pub graph_source: ResolvedGraphSource,
        pub verified_graph: VerifiedStepGraph,
        pub graph_digest: String,
        pub baselines: BTreeMap<BaselineTier, ResolvedBaseline>,
        pub batch_invariant: bool,
        pub kl_budget: Option<f64>,
        pub metadata: BTreeMap<String, String>,
    }
    impl ResolvedProfile {
        /// Verifies that every module declared in `verified` is binary-compatible with this profile's
        /// `target_sm`, collecting all incompatibilities in a single pass.
        pub fn check_graph_target_sm(&self, verified: &VerifiedStepGraph) -> Result<(), VerifyErrors>;
        /// Applies `patch` onto `op_name` in this profile's verified graph, re-runs full static
        /// verification, and verifies that all resulting modules remain compatible with `self.target_sm`.
        pub fn apply_patch(&self, op_name: &str, patch: &OpPatch) -> Result<VerifiedStepGraph, VerifyErrors>;
    }

    /// One inclusive shape tile entry for [`GraphPass::TileOp`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenTile {
        pub min: u64,
        pub max: u64,
        pub source: PatchSource,
    }

    /// Closed set of frozen verification baseline tiers aligned with built-in corpus tiers.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum BaselineTier {
        Smoke,
        Standard,
        Custom,
    }
    impl BaselineTier {
        /// Canonical lowercase tier identifier.
        pub const fn as_str(self) -> &'static str;
        /// Parses a baseline tier string (`"smoke"`, `"standard"`, or `"custom"`).
        pub fn parse(raw: &str) -> Result<Self, Diagnostic>;
    }

    /// Stable call selector immune to index shifting across earlier fusion passes.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CallSelector {
        Id {
            id: CallId,
        },
        OpOccurrence {
            op: String,
            occurrence: usize,
        },
    }

    /// Single composable `StepGraph` optimization pass.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum GraphPass {
        ReplaceOp {
            op: String,
            source: PatchSource,
        },
        TileOp {
            op: String,
            dim_param: String,
            tiles: Vec<WhenTile>,
        },
        FusePattern(Box<FusePatternSpec>),
        ScheduleLanes {
            program: String,
            rules: Vec<LaneRule>,
            auto_derive_after: bool,
        },
        SetPdl {
            op: Option<String>,
            launch_index: Option<usize>,
            enable: bool,
        },
    }

    /// Declarative source of an [`OpPatch`] inside a [`GraphPass`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum PatchSource {
        Inline(Box<OpPatch>),
        File {
            patch_path: String,
        },
        Baseline {
            use_baseline: bool,
        },
    }

    /// Argument binding rule for a fused call produced by [`GraphPass::FusePattern`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum PatternArgBinding {
        FromCall {
            step_offset: usize,
            param: String,
        },
        Literal {
            arg: CallArg,
        },
    }

    /// Role of a static profile manifest inside a model package's profile tree.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ProfileKind {
        Reference,
        Optimized,
        BatchInvariant,
    }
    impl ProfileKind {
        /// Canonical lowercase snake_case representation used in TOML and CLI reports.
        pub const fn as_str(self) -> &'static str;
    }

    /// Provenance metadata recording how a replacement kernel artifact was produced.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ProvenanceKind {
        Authored,
        Mined {
            upstream: String,
            license: String,
            evidence_sha256: String,
        },
    }

    /// Provenance of the active [`VerifiedStepGraph`] selected by a resolved profile.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub enum ResolvedGraphSource {
        PackageDefault,
        File(PathBuf),
    }

    /// Applies an ordered list of [`GraphPass`] transforms to `base`, prunes orphaned entities,
    /// runs full static verification, and checks `swap_graph` compatibility against `base`.
    pub fn apply_passes(base: &StepGraph, passes: &[GraphPass], base_dir: Option<&Path>) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Applies a single [`OpPatch`] to `op_name` on `base`, prunes orphans, verifies static
    /// correctness, and verifies `swap_graph` compatibility.
    pub fn apply_patch(base: &StepGraph, op_name: &str, patch: &OpPatch) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Extracts an existing op's current implementation and referenced modules from `base` into a
    /// self-contained [`OpPatch`] (for example, as a baseline fallback tile in `TileOp`).
    pub fn baseline_patch_for_op(base: &StepGraph, op_name: &str) -> Option<OpPatch>;

    /// Compiles an [`OptRecipe`] over `base`, resolving relative external patch files against `base_dir`.
    pub fn compile_recipe(base: &StepGraph, recipe: &OptRecipe, base_dir: Option<&Path>) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Loads an [`OptRecipe`] from a `.toml` or `.json` file on disk.
    pub fn load_recipe_file(path: &Path) -> Result<OptRecipe, Diagnostic>;

    /// Parses a raw TOML profile string with strict unknown-field and closed-tier-key rejection.
    pub fn parse_profile_str(raw_toml: &str, subject: &str) -> Result<ProfileManifest, Diagnostic>;

    /// Parses an [`OptRecipe`] from JSON text.
    pub fn parse_recipe_json(raw: &str, subject: &str) -> Result<OptRecipe, Diagnostic>;

    /// Parses an [`OptRecipe`] from TOML text.
    pub fn parse_recipe_toml(raw: &str, subject: &str) -> Result<OptRecipe, Diagnostic>;

    /// Resolves `profile_path` and its inheritance chain against `expected_package_id` and
    /// `default_graph`, collecting all static violations in a single pass.
    pub fn resolve_profile(profile_path: &Path, expected_package_id: &str, default_graph: &StepGraph) -> Result<ResolvedProfile, VerifyErrors>;

    /// Tiles `op_name` across disjoint inclusive `(min, max, OpPatch)` ranges on `dim_param`,
    /// verifying static correctness and `swap_graph` compatibility.
    pub fn tile_op(base: &StepGraph, op_name: &str, dim_param: &str, tiles: &[(u64, u64, OpPatch)]) -> Result<VerifiedStepGraph, VerifyErrors>;
}

/// Model-package trait contract, serving-role bindings, step batch I/O types, role projection,
/// and persistent state pool specifications.
pub mod model {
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
        /// Optional callback recording anonymized request arrival/lifecycle events.
        fn record_request_event(&mut self, _event: AnonymizedRequestEvent) -> Result<(), FatalEngineError>;
    }

    /// Core pure-CPU contract implemented by every standalone model package.
    pub trait ModelPackage: Send + Sync {
        /// Stable model package identifier (typically `env!("CARGO_PKG_NAME")`) used to bind
        /// profile manifests to their owning standalone model package.
        fn package_id(&self) -> &str;
        /// Advertised northbound engine capabilities (sampling, logprobs, max context, parser hint).
        fn capabilities(&self) -> Capabilities;
        /// Opaque byte-level dynamic persistent state specifications (`Paged`, `PerSeq`).
        fn state_specs(&self) -> Vec<StateSpec>;
        /// External serving-role bindings mapping `StepGraph` buffers and programs to serving roles.
        fn serving_bindings(&self) -> ServingBindings;
        /// External checkpoint weight bindings mapping `Weight(External)` and `Staging` buffers to
        /// safetensors/checkpoint source expressions.
        fn weight_bindings(&self) -> WeightBindings;
        /// Constructs and exports conservative pure-data reference [`StepGraph`] artifacts.
        fn build_reference_graphs(&self) -> BTreeMap<String, StepGraph>;
        /// Host-side dynamic control flow selecting the active step program and staging inputs.
        fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch;
    }

    /// Sink receiving anonymized request lifecycle events for offline deterministic policy replay.
    pub trait RequestTraceSink: Send {
        /// Records one anonymized request event (zero raw prompt text).
        fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic>;
        /// Flushes and finalizes the underlying trace file (idempotent).
        fn finish(&mut self) -> Result<(), Diagnostic>;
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

    /// Sink receiving per-step scheduled sequence shapes `(step, program, q_lens, seq_lens, step_us)`
    /// for offline workload synthesis and fidelity self-checking without coupling online runtimes or
    /// servers to Parquet/Arrow crates.
    pub trait StepTraceSink: Send {
        /// Records one scheduled batch's logical step, dispatched program name, per-sequence
        /// `(query_len, seq_len)` vectors, and measured GPU step latency in microseconds.
        fn record_step(&mut self, step: u64, program: &str, q_lens: &[u32], seq_lens: &[u32], step_us: u64) -> Result<(), Diagnostic>;
        /// Flushes any buffered trace rows and finalizes the underlying sink (idempotent).
        fn finish(&mut self) -> Result<(), Diagnostic>;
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

    /// Single anonymized request arrival event recorded for deterministic offline policy replay.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct AnonymizedRequestEvent {
        pub request_id: u64,
        pub arrival_us: u64,
        pub tenant_id: String,
        pub prompt_tokens: usize,
        pub output_tokens: usize,
        pub shared_prefix_id: Option<u64>,
        pub shared_prefix_tokens: usize,
        pub turn_end_tokens: Vec<usize>,
        pub abort_after_tokens: Option<usize>,
    }
    impl AnonymizedRequestEvent {
        /// Generates deterministic synthetic token IDs matching `prompt_tokens` and sharing identical
        /// leading tokens across all requests with the same `shared_prefix_id`.
        pub fn synthesize_prompt_tokens(&self, vocab_size: u32) -> Vec<u32>;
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

    /// Single measured bucket row inside a GPU-calibrated [`BenchLatencyTable`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchLatencyEntry {
        pub program: String,
        pub is_single_token_step: bool,
        pub batch_seqs: usize,
        pub query_tokens: usize,
        pub context_tokens: usize,
        pub p50_us: f64,
    }

    /// GPU-measured step latency lookup table exported by `makos bench` and consumed directly by
    /// offline pure-CPU policy replay simulators (zero theoretical cost formulas).
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchLatencyTable {
        pub target_sm: String,
        pub profile_name: String,
        pub entries: Vec<BenchLatencyEntry>,
    }
    impl BenchLatencyTable {
        /// Estimates step latency in microseconds for `(is_single_token_step, batch_seqs, query_tokens,
        /// mean_context_tokens)` by distance-weighted inverse interpolation over measured GPU buckets.
        pub fn estimate_step_us(&self, is_single_token_step: bool, batch_seqs: usize, query_tokens: usize, mean_context_tokens: usize) -> f64;
        /// Parses a [`BenchLatencyTable`] from JSON text.
        pub fn from_json_str(raw: &str, subject: &str) -> Result<Self, Diagnostic>;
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

    /// Driver bindings, persistent state specs, and capabilities projected mechanically from a
    /// [`VerifiedStepGraph`] and [`ServingBindings`].
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct GraphRoleBindings {
        pub inputs: BTreeMap<InputRole, String>,
        pub outputs: BTreeMap<OutputRole, String>,
        pub states: BTreeMap<String, StateKind>,
        pub step_programs: Vec<ProgramRoleBindings>,
        pub capabilities: Capabilities,
    }
    impl GraphRoleBindings {
        /// Projects driver buffer bindings, persistent states, step programs, and [`Capabilities`]
        /// from `verified` and `serving`, collecting all projection errors in a single pass.
        pub fn project(verified: &VerifiedStepGraph, serving: &ServingBindings, max_context_tokens: usize, tool_parser_hint: Option<String>) -> Result<Self, RoleBindingErrors>;
    }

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

    /// Projected compute program discovered from a verified graph and [`ServingBindings`].
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ProgramRoleBindings {
        pub name: String,
        pub graph_capture: bool,
        pub batch_role: BatchRole,
        pub reads_inputs: BTreeSet<InputRole>,
        pub writes_outputs: BTreeSet<OutputRole>,
        pub accesses_states: BTreeSet<String>,
        pub supports_sampling: bool,
        pub supports_logprobs: bool,
        pub supports_logit_mask: bool,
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

    /// Single-pass collection of all projection diagnostics.
    // traits: Clone, Debug, Default, Display, Error, Eq, PartialEq, Send, Sync
    pub struct RoleBindingErrors {
        pub errors: Vec<RoleBindingError>,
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
        pub graph_name: String,
        pub program_name: String,
    }

    /// Execution result of one forward + sampling step.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct StepExecOutput {
        pub sampled_tokens: Vec<Option<TokenOutput>>,
        pub step_us: u64,
        pub program_name: String,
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

    /// Measured `VeriCache` tier transfer latency and bandwidth curves used by offline policy
    /// simulation and `fetch-vs-recompute` gating.
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VeriCacheCurve {
        pub real_page_bytes: usize,
        pub dram_fetch_fixed_us: f64,
        pub dram_fetch_gbps: f64,
        pub dram_publish_fixed_us: f64,
        pub dram_publish_gbps: f64,
        pub nvme_fetch_fixed_us: f64,
        pub nvme_fetch_gbps: f64,
    }
    impl VeriCacheCurve {
        /// Estimates microseconds to hydrate `pages` from Host DRAM into GPU VRAM.
        pub fn estimate_dram_fetch_us(&self, pages: usize) -> f64;
        /// Estimates microseconds to publish/demote `pages` from GPU VRAM to Host DRAM.
        pub fn estimate_dram_publish_us(&self, pages: usize) -> f64;
        /// Estimates microseconds to hydrate `pages` from Local NVMe into GPU VRAM.
        pub fn estimate_nvme_fetch_us(&self, pages: usize) -> f64;
    }

    /// Complete weight and load-time staging plan derived from a [`VerifiedStepGraph`] paired with
    /// external [`WeightBindings`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightPlan {
        pub weights: BTreeMap<String, WeightSpec>,
        pub stagings: BTreeMap<String, WeightSpec>,
    }
    impl WeightPlan {
        /// Derives the canonical [`WeightPlan`] from `verified` and `bindings`.
        pub fn from_verified(verified: &VerifiedStepGraph, bindings: &WeightBindings) -> Self;
    }

    /// Declarative specification of one resident weight or load-time staging buffer.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightSpec {
        pub dtype: DType,
        pub size_bytes: u64,
        pub bind: Option<WeightBind>,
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

    /// Storage tier where a cached prefix page currently resides (ordered hottest-first).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum PageTier {
        HotGpu,
        HostDram,
        LocalNvme,
        Remote,
    }

    /// Errors surfaced by [`Pool`], [`Lease`], [`crate::PrefixIndex`], and key derivation.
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

    /// Errors reported when projecting [`ServingBindings`] onto a [`VerifiedStepGraph`].
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum RoleBindingError {
        InvalidMaxContextTokens {
            actual: usize,
        },
        UnknownBoundBuffer {
            role: String,
            buffer: String,
        },
        InvalidBufferKind {
            role: String,
            buffer: String,
            expected: &'static str,
        },
        UnknownBatchVar {
            program: String,
            var: String,
        },
        MissingRequiredRole {
            detail: String,
        },
        IncompleteSamplingRoles {
            has_seeds: bool,
            has_temps: bool,
        },
        InvalidRoleDType {
            role: String,
            buffer: String,
            expected: &'static str,
            actual: DType,
        },
        InactiveBoundRole {
            role: String,
            buffer: String,
            expected_access: &'static str,
        },
        ProgramMissingRole {
            program: String,
            role: String,
            buffer: String,
            expected_access: &'static str,
        },
        MissingBatchRole {
            program: String,
        },
        NoStepProgram,
    }

    /// Pure-CPU multi-rank sharding rule for distributed state pools.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum StateShard {
        ByPosition {
            world_size: u32,
        },
        ByHeads {
            world_size: u32,
            segments: u32,
        },
    }
    impl StateShard {
        /// Validates shard parameters.
        pub fn validate(&self) -> Result<(), PoolError>;
        /// Maps a global token position to `(owner_rank, local_position)` for `ByPosition` sharding.
        pub fn position_owner_and_local(&self, global_pos: usize) -> Result<(u32, usize), PoolError>;
        /// Inverse mapping from `(rank, local_position)` back to global token position.
        pub fn local_to_global_position(&self, rank: u32, local_pos: usize) -> Result<usize, PoolError>;
        /// Returns the half-open segment range owned by `rank` for `ByHeads` sharding.
        pub fn head_segment_range(&self, rank: u32) -> Result<Range<u32>, PoolError>;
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

    /// Permanently reserved slot index used by kernels for invalid or padded rows.
    pub const NULL_SLOT_ID: u32 = 0u32;

    /// Formats anonymized request events as deterministic newline-delimited JSON.
    pub fn format_request_trace_jsonl(events: &[AnonymizedRequestEvent]) -> Result<String, Diagnostic>;

    /// Packs per-sequence page tables into a contiguous `[seqs, max_pages_per_seq]` buffer,
    /// zero-padding shorter tables and truncating tables exceeding `max_pages_per_seq`.
    pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32>;

    /// Parses newline-delimited JSON ([`AnonymizedRequestEvent`] per non-empty line).
    pub fn parse_request_trace_jsonl(raw: &str, subject: &str) -> Result<Vec<AnonymizedRequestEvent>, Diagnostic>;

    /// Computes aligned full-page token lengths where a `PerSeq` recurrent-state checkpoint should be
    /// captured for a prompt, honoring explicit [`History::Boundary`] turn positions and skipping
    /// positions already covered by `hydrated_tokens`.
    pub fn plan_per_seq_snapshot_targets(history: &History, prompt_len: usize, hydrated_tokens: usize, tokens_per_page: usize) -> BTreeSet<usize>;

    /// Computes the recommended `VeriCache` `frame_size` for a model's paged [`StateSpec`] set.
    pub fn recommended_frame_size(specs: &[StateSpec]) -> Result<usize, PoolError>;

    /// Computes the recommended `VeriCache` `frame_size` for a model's merged [`StateSpec::PerSeq`]
    /// arena, or `Ok(None)` when no per-sequence state is declared.
    pub fn recommended_per_seq_frame_size(specs: &[StateSpec]) -> Result<Option<usize>, PoolError>;

    /// Builds a [`StateDecl`] from a [`StateSpec`] so model packages declare dynamic state layouts once.
    pub fn state_spec_to_decl(spec: &StateSpec, export: bool) -> StateDecl;

    /// Converts a pure-CPU [`StateSpec`] into its matching [`StateKind`].
    pub fn state_spec_to_kind(spec: &StateSpec) -> StateKind;

    /// Derives canonical [`StateSpec`] descriptors directly from a [`StepGraph`]'s `states`.
    pub fn state_specs_from_graph(graph: &StepGraph) -> Vec<StateSpec>;
}

/// Standalone CLI runner entrypoints, runtime bundle configuration, offline tokenizer hook, and
/// step-trace recording.
#[cfg(feature = "cli")]
pub mod app {
    /// Minimal model-supplied offline tokenizer hook bridging CLI text/corpus inputs and token IDs
    /// while keeping `makos-cli` 100% model-agnostic and frontend-free.
    pub trait ModelTokenizer: Send + Sync {
        /// Encodes a structured chat conversation into rendered model prompt tokens.
        fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, Diagnostic>;
        /// Encodes a plain user text string into rendered prompt tokens (for `run --prompt`).
        fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic>;
        /// Decodes generated token IDs back into human-readable text.
        fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic>;
    }

    /// Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.
    // traits: Send, Sync
    pub struct AnonymizedRequestTraceWriter { /* opaque */ }
    impl AnonymizedRequestTraceWriter {
        /// Creates an anonymized request-trace JSONL file at `path`.
        pub fn create(path: impl Into<PathBuf>) -> Result<Self, VerifyError>;
        /// Creates `request_trace.jsonl` inside `dir`.
        pub fn create_in_dir(dir: &Path) -> Result<Self, VerifyError>;
        /// Output file path.
        pub fn path(&self) -> &Path;
        /// Total anonymized request rows written.
        pub fn total_rows(&self) -> u64;
    }

    /// Arguments for `makos bench`.
    // traits: Clone, Debug, Send, Sync
    pub struct BenchArgs {
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub workload: Option<PathBuf>,
        pub candidate: Vec<PathBuf>,
        pub recipe: Option<PathBuf>,
        pub samples: usize,
        pub warmup: usize,
        pub sandbox_timeout_secs: u64,
        pub skip_sandbox: bool,
        pub correctness_max_abs: f32,
        pub guard_max_regression: f64,
        pub when_var: Option<String>,
        pub export_table: Option<PathBuf>,
        pub out_graph: Option<PathBuf>,
        pub out_profile_analysis: Option<PathBuf>,
    }

    /// Top-level CLI arguments accepted by standalone `makos` model package binaries.
    // traits: Clone, Debug, Send, Sync
    pub struct CliArgs {
        pub json: bool,
        pub report_out: Option<PathBuf>,
        pub eager: bool,
        pub command: CliCommand,
    }

    /// Arguments for `makos diff`.
    // traits: Clone, Debug, Send, Sync
    pub struct DiffArgs {
        pub profile_a: Option<PathBuf>,
        pub graph_a: Option<PathBuf>,
        pub profile_b: Option<PathBuf>,
        pub graph_b: Option<PathBuf>,
        pub candidate: Option<PathBuf>,
        pub tier: Option<String>,
        pub program: Option<String>,
        pub prompt_tokens: Option<String>,
        pub baseline: Option<PathBuf>,
        pub source: Option<String>,
        pub step_index: usize,
        pub atol: f64,
        pub rtol: f64,
        pub export_dir: Option<PathBuf>,
    }

    /// Configuration for [`spawn_gpu_scheduler`] and [`spawn_gpu_scheduler_with`].
    // traits: Clone, Debug, Default, Send, Sync
    pub struct GpuSchedulerConfig {
        pub max_queue_depth: usize,
        pub eager_mode: bool,
        pub supports_sampling: bool,
        pub vericache_dram_frames: u32,
        pub vericache_per_seq_dram_frames: Option<u32>,
        pub vericache_nvme_dir: Option<PathBuf>,
        pub vericache_nvme_frames: u32,
        pub vericache_per_seq_nvme_frames: Option<u32>,
        pub vericache_tenant_id: String,
        pub policy_params_path: Option<PathBuf>,
        pub single_token_batch_buckets: Vec<usize>,
    }

    /// Complete standalone model runtime configuration shared across online serving and CLI drivers.
    // traits: Send, Sync
    pub struct ModelRuntimeBundle {
        pub package: Box<dyn ModelPackage>,
        pub vocab_size: usize,
        pub eos_token_ids: Vec<u32>,
        pub default_graph_name: String,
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

    /// Arguments for `makos recipe`.
    // traits: Clone, Debug, Send, Sync
    pub struct RecipeArgs {
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub recipe: PathBuf,
        pub out: Option<PathBuf>,
    }

    /// Arguments for `makos record`.
    // traits: Clone, Debug, Send, Sync
    pub struct RecordArgs {
        pub corpus: String,
        pub extra_corpus: Vec<PathBuf>,
        pub out: Option<PathBuf>,
        pub top_k: usize,
        pub batch_size: usize,
        pub noise_batch_size: usize,
        pub temperature: f32,
        pub seed: u64,
        pub max_tokens: Option<usize>,
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
    }

    /// Arguments for `makos run`.
    // traits: Clone, Debug, Send, Sync
    pub struct RunArgs {
        pub prompt: Option<String>,
        pub prompt_tokens: Option<String>,
        pub turns_json: Option<PathBuf>,
        pub max_tokens: usize,
        pub temperature: f32,
        pub seed: u64,
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub candidate: Option<PathBuf>,
        pub export_graph: Option<PathBuf>,
        pub dump_logits: Option<PathBuf>,
        pub dump_call_tensors: Option<PathBuf>,
        pub dump_calls: Option<String>,
        pub vericache_dram_frames: Option<u32>,
        pub vericache_per_seq_dram_frames: Option<u32>,
        pub vericache_nvme_dir: Option<PathBuf>,
        pub vericache_nvme_frames: u32,
        pub vericache_per_seq_nvme_frames: Option<u32>,
        pub vericache_tenant: String,
        pub evict_gpu_between_turns: bool,
    }

    /// Arguments for `makos sandbox`.
    // traits: Clone, Debug, Send, Sync
    pub struct SandboxArgs {
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub candidate: PathBuf,
        pub timeout_secs: u64,
        pub device: i32,
        pub artifact_root: Vec<PathBuf>,
    }

    /// Hidden worker arguments used internally by `makos sandbox-worker`.
    // traits: Clone, Debug, Send, Sync
    pub struct SandboxWorkerArgs {
        pub graph: PathBuf,
        pub candidate: PathBuf,
        pub device: i32,
        pub artifact_root: Vec<PathBuf>,
    }

    /// Optional CUDA Graph shape bucketing configuration for pure single-token autoregressive steps.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct ShapeBucketingConfig {
        pub single_token_batch_buckets: Vec<usize>,
    }
    impl ShapeBucketingConfig {
        /// Selects the smallest configured bucket `B` satisfying `actual_seqs <= B <= max_batch_seqs`.
        pub fn select_bucket(&self, actual_seqs: usize, max_batch_seqs: usize) -> Option<usize>;
    }

    /// Buffered Parquet writer recording per-step `(step, program, q_lens, seq_lens, step_us)` shapes
    /// with minimal per-step CPU overhead.
    // traits: Send
    pub struct StepTraceWriter { /* opaque */ }
    impl StepTraceWriter {
        /// Creates a new step-trace Parquet file at `path` (creating parent directories if needed).
        pub fn create(path: impl Into<PathBuf>) -> Result<Self, VerifyError>;
        /// Creates a new step-trace Parquet file inside `dir` named `step_trace.parquet`.
        pub fn create_in_dir(dir: &Path) -> Result<Self, VerifyError>;
        /// Creates a new step-trace Parquet file with an explicit row-group flush threshold.
        pub fn create_with_flush_rows(path: impl Into<PathBuf>, flush_rows: usize) -> Result<Self, VerifyError>;
        /// Output Parquet file path.
        pub fn path(&self) -> &Path;
        /// Total rows recorded (flushed + buffered).
        pub fn total_rows(&self) -> u64;
        /// Appends one scheduled step shape, flushing automatically once the in-memory batch fills.
        pub fn record_step(&mut self, step: u64, program: &str, q_lens: &[u32], seq_lens: &[u32], step_us: u64) -> Result<(), VerifyError>;
        /// Flushes all buffered step rows into a Parquet row group.
        pub fn flush(&mut self) -> Result<(), VerifyError>;
        /// Flushes remaining rows, writes the Parquet footer, and returns total recorded rows.
        pub fn finish(self) -> Result<u64, VerifyError>;
    }

    /// Arguments for `makos test`.
    // traits: Clone, Debug, Send, Sync
    pub struct TestArgs {
        pub profile: Option<PathBuf>,
        pub tier: Option<String>,
        pub baseline: Option<PathBuf>,
        pub baseline_sha256: Option<String>,
        pub graph: Option<PathBuf>,
        pub candidate: Option<PathBuf>,
        pub batch_size: usize,
        pub kl: Option<f64>,
        pub batch_invariant: bool,
    }

    /// Arguments for `makos verify`.
    // traits: Clone, Debug, Send, Sync
    pub struct VerifyArgs {
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub candidate: Option<PathBuf>,
        pub recipe: Option<PathBuf>,
        pub kernel_index: Option<PathBuf>,
        pub blobs_dir: Option<PathBuf>,
        pub check_artifacts: bool,
        pub check_baselines: bool,
    }

    /// Arguments for `makos workload`.
    // traits: Clone, Debug, Send, Sync
    pub struct WorkloadArgs {
        pub trace: PathBuf,
        pub out: PathBuf,
        pub max_fidelity_error: f64,
        pub allow_low_fidelity: bool,
    }

    /// Supported CLI subcommands.
    // traits: Clone, Debug, Send, Sync
    pub enum CliCommand {
        Verify(VerifyArgs),
        Run(RunArgs),
        Record(RecordArgs),
        Test(TestArgs),
        Diff(DiffArgs),
        Workload(WorkloadArgs),
        Recipe(RecipeArgs),
        Sandbox(SandboxArgs),
        Bench(BenchArgs),
        SandboxWorker(SandboxWorkerArgs),
    }

    /// Error returned by pure-CPU verification, Parquet I/O, or runner backends.
    pub type VerifyError = Diagnostic;

    /// Returns `true` for subcommands that do not require loading model safetensors weights
    /// (`verify`, `workload`, `recipe`, `sandbox`, `sandbox-worker`).
    pub const fn is_weightless_command(cmd: &CliCommand) -> bool;

    /// Executes pre-parsed [`CliArgs`] against `bundle` and `tokenizer`, emits the formatted report
    /// to `stdout` (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`),
    /// or `2` (`INCONCLUSIVE`).
    pub fn run_cli_args(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer, args: &CliArgs) -> i32;

    /// Parses OS command-line arguments and executes the selected subcommand against `bundle`
    /// and `tokenizer`, printing the unified report to `stdout` and returning the contract exit code
    /// (`0`/`1`/`2`).
    pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer) -> i32;

    /// Executes `CliCommand::Verify` purely on CPU (zero GPU, zero tokenizer, zero safetensors weights),
    /// emits the formatted report to `stdout` (plus optional `--report-out`), and returns exit code
    /// `0` (`PASS`), `1` (`FAIL`), or `2` (`INCONCLUSIVE`).
    pub fn run_verify_with_package(package: &dyn ModelPackage, default_graph_name: &str, artifact_roots: &[PathBuf], args: &CliArgs) -> i32;

    /// Executes any weightless subcommand (`verify`, `workload`, `recipe`, `sandbox`, or hidden
    /// `sandbox-worker`) without opening or materializing model safetensors weights.
    pub fn run_weightless_with_package(package: &dyn ModelPackage, default_graph_name: &str, artifact_roots: &[PathBuf], args: &CliArgs) -> i32;

    /// Convenience wrapper calling [`try_parse_cli_from`] on `std::env::args_os()`.
    pub fn try_parse_cli_env() -> Result<CliArgs, i32>;

    /// Parses CLI arguments from an explicit argv iterator without requiring model packages
    /// to depend directly on `clap`.
    pub fn try_parse_cli_from<I, T>(args: I) -> Result<CliArgs, i32> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone;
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
    impl ServeCliArgs {
        /// Resolves a [`ServeConfig`] by overlaying explicit CLI flags onto `defaults`.
        pub fn to_serve_config(&self, defaults: &ServeCliDefaults) -> ServeConfig;
        /// Translates runtime and caching flags into a [`GpuSchedulerConfig`].
        pub fn to_gpu_scheduler_config(&self) -> GpuSchedulerConfig;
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

    /// Configuration for [`ServeEngine`] and the HTTP server.
    // traits: Clone, Debug, Send, Sync
    pub struct ServeConfig {
        pub model_id: String,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: usize,
        pub max_body_bytes: usize,
        pub created_timestamp: u64,
    }
    impl ServeConfig {
        /// Creates a minimal configuration with the given public model identifier.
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
        /// Renders a model-agnostic [`makos_contract::ChatMessage`] conversation through the loaded
        /// chat template and tokenizer (used by standalone model packages bridging `ModelTokenizer`).
        pub fn render_contract_chat(&self, messages: &[ChatMessage], add_generation_prompt: bool, compute_turn_boundaries: bool) -> Result<RenderedChat, ServeError>;
    }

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

    /// Factory callback injected by model-package binaries to record anonymized request arrival traces
    /// (`request_trace.jsonl`) when `--trace-dir` is enabled.
    pub type RequestTraceSinkFactory = fn(&Path) -> Result<Box<dyn RequestTraceSink>, Diagnostic>;

    /// Factory callback injected by model-package binaries when `--trace-dir` is enabled, keeping
    /// `makos-serve` and `makos-runtime` strictly free of Parquet/Arrow dependencies.
    pub type StepTraceSinkFactory = fn(&Path) -> Result<Box<dyn StepTraceSink>, Diagnostic>;

    /// Spawns the GPU scheduler thread, starts the multi-threaded Tokio runtime, binds the HTTP
    /// listener, and runs the OpenAI-compatible HTTP/SSE server until `Ctrl-C` or fatal engine error.
    pub fn run_serve_cli(bundle: ModelRuntimeBundle, frontend: Arc<TextFrontend>, args: &ServeCliArgs, defaults: &ServeCliDefaults, trace_factory: Option<StepTraceSinkFactory>) -> i32;

    /// Spawns the GPU scheduler thread using a custom generic [`SchedulerFactory`], optional
    /// step-trace and anonymized request-trace factories when `--trace-dir` is passed, and runs the
    /// OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal engine error.
    pub fn run_serve_cli_with_scheduler<F: SchedulerFactory>(bundle: ModelRuntimeBundle, frontend: Arc<TextFrontend>, args: &ServeCliArgs, defaults: &ServeCliDefaults, scheduler_factory: F, trace_factory: Option<StepTraceSinkFactory>, request_trace_factory: Option<RequestTraceSinkFactory>) -> i32;

    /// Parses `serve` CLI arguments from an explicit argv iterator (with argv[0] as the command name,
    /// e.g. `&["serve", "--port", "8080"]`) without requiring model packages to depend on `clap`.
    pub fn try_parse_serve_cli_from<I, T>(args: I) -> Result<ServeCliArgs, i32> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone;
}
