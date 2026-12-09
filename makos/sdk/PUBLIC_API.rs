// AUTO-GENERATED PUBLIC INTERFACE HEADER for `makos` (`makos/sdk`) — DO NOT EDIT MANUALLY.
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// This file is a single-file interface reference (analogous to a C/C++ public header)
// listing every public module, struct field, enum variant, trait, constant, and function
// exposed to standalone model packages, with all implementation bodies stripped.

/// Declarative single-step GPU command buffer IR, builders, op manifests, profiles, and static
/// verification.
pub mod ir {
    /// Raw `[baselines.<tier>]` entry requiring both a path and a pinned lowercase 64-hex SHA-256.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BaselineSpec {
        pub path: String,
        pub sha256: String,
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

    /// Strongly typed buffer declaration.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BufferDecl {
        pub kind: BufferKind,
        pub dtype: DType,
        pub size_bytes: ScalarExpr,
        pub export: bool,
    }

    /// Fluent call-site argument and lane/dependency builder.
    // traits: Clone, Debug, Send, Sync
    pub struct CallBuilder { /* opaque */ }
    impl CallBuilder {
        /// Creates a [`CallBuilder`] targeting `op` on lane `0` with no explicit `after` edges.
        pub fn new(op: impl Into<String>) -> Self;
        /// Binds formal parameter `param` to `buffer` at byte offset `0`.
        pub fn buf(&mut self, param: impl Into<String>, buffer: impl Into<String>) -> &mut Self;
        /// Binds formal parameter `param` to `buffer` at `byte_offset`.
        pub fn buf_at(&mut self, param: impl Into<String>, buffer: impl Into<String>, byte_offset: ScalarExpr) -> &mut Self;
        /// Binds multiple `(param, buffer)` pairs at byte offset `0`.
        pub fn bufs<P, B, I>(&mut self, pairs: I) -> &mut Self where P: Into<String>, B: Into<String>, I: IntoIterator<Item = (P, B)>;
        /// Binds formal parameter `param` to persistent `state` at byte offset `0`.
        pub fn state(&mut self, param: impl Into<String>, state: impl Into<String>) -> &mut Self;
        /// Binds formal parameter `param` to persistent `state` at `byte_offset`.
        pub fn state_at(&mut self, param: impl Into<String>, state: impl Into<String>, byte_offset: ScalarExpr) -> &mut Self;
        /// Binds scalar formal parameter `param` to `expr`.
        pub fn scalar(&mut self, param: impl Into<String>, expr: ScalarExpr) -> &mut Self;
        /// Binds scalar formal parameter `param` to constant `value`.
        pub fn scalar_const(&mut self, param: impl Into<String>, value: u64) -> &mut Self;
        /// Binds scalar formal parameter `param` to raw IEEE-754 bit pattern of `value`.
        pub fn scalar_f32(&mut self, param: impl Into<String>, value: f32) -> &mut Self;
        /// Sets the concurrency lane for this call.
        pub fn lane(&mut self, lane: u32) -> &mut Self;
        /// Adds explicit dependency edges pointing to earlier call indices.
        pub fn after(&mut self, deps: impl IntoIterator<Item = usize>) -> &mut Self;
        /// Consumes the builder and returns the constructed [`CallDecl`].
        pub fn build(self) -> CallDecl;
    }

    /// Single op invocation within a program, with optional concurrency `lane` and `after` edges.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CallDecl {
        pub op: String,
        pub args: BTreeMap<String, CallArg>,
        pub lane: u32,
        pub after: Vec<usize>,
    }

    /// Code-free replacement fragment delivered by kernel authors or mining pipelines.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct Candidate {
        pub target: CandidateTarget,
        pub provenance: CandidateProvenance,
        pub modules: BTreeMap<String, ModuleDecl>,
        pub implementation: OpImpl,
    }

    /// Reproducibility metadata attached to a [`Candidate`] replacement fragment.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CandidateProvenance {
        pub kind: ProvenanceKind,
        pub target_sm: String,
        pub repro_cmd: String,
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
        /// Creates a `KernelArtifact`-category diagnostic (missing binary, digest mismatch, ABI mismatch, forbidden SASS).
        pub fn kernel_artifact(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
        /// Creates a `WeightArtifact`-category diagnostic.
        pub fn weight_artifact(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
        /// Creates a `CallerApi`-category diagnostic.
        pub fn caller_api(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
        /// Creates a `CudaDriver`-category diagnostic (driver, runtime library, or device failure).
        pub fn cuda_driver(subject: impl Into<String>, expected: impl Into<String>, actual: impl Into<String>, message: impl Into<String>) -> Self;
    }

    /// Specification for fusing contiguous occurrences of `op_sequence` inside `program` into
    /// `fused_op` via [`RecipeTransform::FusePattern`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FusePatternSpec {
        pub program: String,
        pub op_sequence: Vec<String>,
        pub fused_op: String,
        pub params: Vec<OpParam>,
        pub arg_bindings: BTreeMap<String, PatternArgBinding>,
        pub provenance: CandidateProvenance,
        pub modules: BTreeMap<String, ModuleDecl>,
        pub implementation: OpImpl,
        pub all_occurrences: bool,
    }

    /// Single GPU launch inside an `OpImpl`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaunchDecl {
        pub target: LaunchTarget,
        pub grid: [ScalarExpr; 3],
        pub block: [u32; 3],
        pub shared_mem: ScalarExpr,
        pub cluster: Option<[u32; 3]>,
        pub pdl: bool,
        pub when: Option<WhenRange>,
        pub args: Vec<LaunchArg>,
    }

    /// Raw single launch specification inside an [`OpManifestEntry`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaunchSpec {
        pub module: Option<String>,
        pub entry: Option<String>,
        pub extern_op: Option<ExternSpec>,
        pub grid: Option<[ExprSpec; 3]>,
        pub block: Option<[U64Spec; 3]>,
        pub shared_mem: Option<ExprSpec>,
        pub cluster: Option<[U64Spec; 3]>,
        pub pdl: bool,
        pub when: Option<WhenSpec>,
        pub args: Vec<LaunchArgSpec>,
    }

    /// Flat caller-supplied configuration constants resolved during [`OpManifest`] materialization.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct ManifestBindings { /* opaque */ }
    impl ManifestBindings {
        /// Creates an empty binding map.
        pub fn new() -> Self;
        /// Binds an unsigned 64-bit integer constant under `name`.
        pub fn u64(self, name: impl Into<String>, value: u64) -> Self;
        /// Binds an unsigned 32-bit integer constant under `name`.
        pub fn u32(self, name: impl Into<String>, value: u32) -> Self;
        /// Binds an IEEE-754 `f32` constant (stored as exact raw bit pattern) under `name`.
        pub fn f32(self, name: impl Into<String>, value: f32) -> Self;
        /// Looks up a bound `u64` constant by name.
        pub fn get_u64(&self, name: &str) -> Option<u64>;
        /// Looks up raw IEEE-754 `f32` bits by name.
        pub fn get_f32_bits(&self, name: &str) -> Option<u32>;
    }

    /// Concrete [`ModuleDecl`]s and [`OpDecl`]s produced by materializing an [`OpManifest`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct MaterializedManifest {
        pub modules: BTreeMap<String, ModuleDecl>,
        pub ops: BTreeMap<String, OpDecl>,
    }

    /// Content-addressed GPU kernel binary artifact declaration.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ModuleDecl {
        pub sha256: String,
        pub source: String,
        pub kind: ModuleKind,
        pub target_sm: String,
    }

    /// Raw `[modules.<name>]` artifact entry inside an [`OpManifest`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ModuleManifestEntry {
        pub source: String,
        pub sha256: String,
        pub kind: Option<String>,
        pub target_sm: String,
    }

    /// Structured `param` or `scratch` launch argument with optional `byte_offset`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OffsetResourceArgSpec {
        pub name: String,
        pub byte_offset: Option<ExprSpec>,
    }

    /// Op declaration separating formal interface from replaceable implementation.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpDecl {
        pub params: Vec<OpParam>,
        pub implementation: OpImpl,
    }

    /// Concrete implementation body of an op (replaceable without modifying call sites).
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpImpl {
        pub scratch: BTreeMap<String, ScratchDecl>,
        pub launches: Vec<LaunchDecl>,
    }

    /// Declarative manifest describing optional `[modules]` and `[ops]` entries in TOML or JSON.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpManifest {
        pub modules: BTreeMap<String, ModuleManifestEntry>,
        pub ops: BTreeMap<String, OpManifestEntry>,
    }
    impl OpManifest {
        /// Materializes every module and op in this manifest, collecting all diagnostics in one pass.
        pub fn materialize(&self, bindings: &ManifestBindings) -> Result<MaterializedManifest, VerifyErrors>;
        /// Materializes a single named op (useful for selective loading or `Candidate` assembly).
        pub fn materialize_op(&self, name: &str, bindings: &ManifestBindings) -> Result<OpDecl, VerifyErrors>;
    }

    /// Raw `[ops.<name>]` entry inside an [`OpManifest`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpManifestEntry {
        pub params: Vec<OpParamSpec>,
        pub scratch: BTreeMap<String, ScratchSpec>,
        pub launches: Vec<LaunchSpec>,
    }

    /// Formal parameter in an `OpDecl` interface.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpParam {
        pub name: String,
        pub kind: ParamKind,
        pub access: ParamAccess,
    }

    /// Raw formal parameter declaration inside an [`OpManifestEntry`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpParamSpec {
        pub name: String,
        pub kind: String,
        pub dtype: Option<String>,
        pub access: Option<String>,
    }

    /// Structured byte-packed C-ABI parameter struct specification.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PackArgSpec {
        pub total_bytes: U64Spec,
        pub fields: Vec<PackFieldSpec>,
    }

    /// Field packed at a fixed byte offset inside a C-ABI kernel parameter struct.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PackField {
        pub byte_offset: u32,
        pub width_bytes: u32,
        pub value: Box<LaunchArg>,
    }

    /// Structured byte-packed C-ABI parameter field specification.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PackFieldSpec {
        pub byte_offset: U64Spec,
        pub width_bytes: U64Spec,
        pub value: Box<LaunchArgSpec>,
    }

    /// Declarative byte-packed parameter struct for direct bare-kernel ABI binding.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PackStruct {
        pub total_bytes: u32,
        pub fields: Vec<PackField>,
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

    /// Accumulates calls within a program and returns each call's index for bug-free `after` edges.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct ProgramBuilder { /* opaque */ }
    impl ProgramBuilder {
        /// Creates an empty [`ProgramBuilder`].
        pub fn new() -> Self;
        /// Appends one op invocation configured via [`CallBuilder`] and returns its call index.
        pub fn call(&mut self, op: impl Into<String>, f: impl FnOnce(&mut CallBuilder) -> &mut CallBuilder) -> usize;
        /// Appends a pre-constructed [`CallDecl`] and returns its call index.
        pub fn push(&mut self, call: CallDecl) -> usize;
        /// Number of calls recorded so far.
        pub fn len(&self) -> usize;
        /// Returns `true` if no calls have been added yet.
        pub fn is_empty(&self) -> bool;
        /// Consumes the builder and returns the accumulated call list.
        pub fn into_calls(self) -> Vec<CallDecl>;
    }

    /// Ordered sequence of op calls with explicit concurrency lanes and dependencies.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProgramDecl {
        pub kind: ProgramKind,
        pub calls: Vec<CallDecl>,
    }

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
        /// Validates this rank assignment against a `StepGraph`'s declared [`TopologyDecl`] and
        /// materializes an explicit per-group assignment map:
        /// - Topology groups of size `1` default to `(rank = 0, world_size = 1)` when omitted;
        /// - Topology groups of size `> 1` MUST be explicitly assigned with matching `world_size`.
        pub fn for_topology(&self, topology: &TopologyDecl) -> Result<Self, Diagnostic>;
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
        /// Splices `candidate` onto this profile's verified graph, re-runs full static verification,
        /// and verifies that all resulting modules remain compatible with this profile's `target_sm`.
        pub fn splice_candidate(&self, candidate: &Candidate) -> Result<VerifiedStepGraph, VerifyErrors>;
    }

    /// Structured typed scalar launch argument.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ScalarArgSpec {
        pub dtype: String,
        pub expr: ExprSpec,
    }

    /// Op-private temporary scratch buffer shared across launches inside one op invocation.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ScratchDecl {
        pub dtype: DType,
        pub size_bytes: ScalarExpr,
    }

    /// Raw op-private scratch buffer declaration inside an [`OpManifestEntry`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ScratchSpec {
        pub dtype: String,
        pub size_bytes: ExprSpec,
    }

    /// Persistent fixed-address state pool declaration referenced by kernels.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StateDecl {
        pub kind: StateKind,
        pub export: bool,
        pub shard: Option<StateShardDecl>,
    }

    /// Ergonomic builder for assembling [`StepGraph`] objects programmatically.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct StepBuilder { /* opaque */ }
    impl StepBuilder {
        /// Creates an empty [`StepBuilder`].
        pub fn new() -> Self;
        /// Declares a dynamic runtime scalar variable with upper bound `max`.
        pub fn var(self, name: impl Into<String>, max: u64) -> Self;
        /// Declares an SPMD rank topology group.
        pub fn topology_group(self, name: impl Into<String>, size: u32) -> Self;
        /// Declares a typed GPU/host buffer.
        pub fn buffer(self, name: impl Into<String>, decl: BufferDecl) -> Self;
        /// Inserts multiple typed GPU/host buffers from an iterator.
        pub fn buffers<K, I>(self, iter: I) -> Self where K: Into<String>, I: IntoIterator<Item = (K, BufferDecl)>;
        /// Declares an opaque persistent state pool reference.
        pub fn state(self, name: impl Into<String>, decl: StateDecl) -> Self;
        /// Inserts multiple opaque persistent state pool references from an iterator.
        pub fn states<K, I>(self, iter: I) -> Self where K: Into<String>, I: IntoIterator<Item = (K, StateDecl)>;
        /// Declares a content-addressed `.cubin` or `.nv_fatbin` module artifact.
        pub fn module(self, name: impl Into<String>, decl: ModuleDecl) -> Self;
        /// Inserts multiple module artifacts from an iterator.
        pub fn modules<K, I>(self, iter: I) -> Self where K: Into<String>, I: IntoIterator<Item = (K, ModuleDecl)>;
        /// Declares an op interface and implementation.
        pub fn op(self, name: impl Into<String>, decl: OpDecl) -> Self;
        /// Inserts multiple op declarations from an iterator.
        pub fn ops<K, I>(self, iter: I) -> Self where K: Into<String>, I: IntoIterator<Item = (K, OpDecl)>;
        /// Inserts all modules and ops from a [`MaterializedManifest`].
        pub fn load_manifest(self, manifest: MaterializedManifest) -> Self;
        /// Declares a non-exported role-annotated `Input` buffer.
        pub fn input_buf(self, name: impl Into<String>, fill: InputRole, dtype: DType, size_bytes: ScalarExpr) -> Self;
        /// Declares a non-exported role-annotated `Output` buffer.
        pub fn output_buf(self, name: impl Into<String>, role: OutputRole, dtype: DType, size_bytes: ScalarExpr) -> Self;
        /// Declares a non-exported step-local `Workspace` buffer.
        pub fn workspace(self, name: impl Into<String>, dtype: DType, size_bytes: ScalarExpr) -> Self;
        /// Declares a non-exported resident `Weight` buffer bound directly from checkpoint tensors.
        pub fn weight_bound(self, name: impl Into<String>, dtype: DType, size_bytes: u64, bind: WeightBind) -> Self;
        /// Declares a non-exported resident `Weight` buffer initialized at load time by `Derive`/`Once`.
        pub fn weight_derived(self, name: impl Into<String>, dtype: DType, size_bytes: u64) -> Self;
        /// Declares a non-exported load-time temporary `Source` buffer consumed by `Derive`.
        pub fn source_buf(self, name: impl Into<String>, dtype: DType, size_bytes: u64, bind: WeightBind) -> Self;
        /// Declares a `Step`, `Derive`, or `Once` program.
        pub fn program(self, name: impl Into<String>, decl: ProgramDecl) -> Self;
        /// Declares a `ProgramKind::Derive` program built via [`ProgramBuilder`].
        pub fn derive_program(self, name: impl Into<String>, f: impl FnOnce(&mut ProgramBuilder)) -> Self;
        /// Declares a `ProgramKind::Once` program built via [`ProgramBuilder`].
        pub fn once_program(self, name: impl Into<String>, f: impl FnOnce(&mut ProgramBuilder)) -> Self;
        /// Declares a `ProgramKind::Step` program built via [`ProgramBuilder`].
        pub fn step_program(self, name: impl Into<String>, graph_capture: bool, batch_role: Option<BatchRole>, f: impl FnOnce(&mut ProgramBuilder)) -> Self;
        /// Consumes the builder and returns the unverified [`StepGraph`].
        pub fn build(self) -> StepGraph;
        /// Consumes the builder and runs exhaustive static verification.
        pub fn verify(self) -> Result<VerifiedStepGraph, VerifyErrors>;
    }

    /// Complete single-step GPU command buffer specification.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepGraph {
        pub vars: BTreeMap<String, VarDecl>,
        pub topology: TopologyDecl,
        pub buffers: BTreeMap<String, BufferDecl>,
        pub states: BTreeMap<String, StateDecl>,
        pub modules: BTreeMap<String, ModuleDecl>,
        pub ops: BTreeMap<String, OpDecl>,
        pub programs: BTreeMap<String, ProgramDecl>,
    }

    /// Declarative optimization recipe compiled over a base [`StepGraph`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepRecipe {
        pub name: String,
        pub description: String,
        pub transforms: Vec<RecipeTransform>,
    }

    /// Structured TMA `CUtensorMap` descriptor specification.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TensorMapArgSpec {
        pub base: String,
        pub dtype: String,
        pub dims: Vec<U64Spec>,
        pub box_dims: Vec<U64Spec>,
        pub strides: Vec<U64Spec>,
        pub swizzle: Option<String>,
    }

    /// Declarative 128-byte TMA tensor map encoded at load time via `cuTensorMapEncodeTiled`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TensorMapDecl {
        pub base: TensorMapBase,
        pub dtype: DType,
        pub dims: Vec<u64>,
        pub box_dims: Vec<u32>,
        pub strides: Vec<u64>,
        pub swizzle: SwizzleMode,
    }

    /// SPMD rank-group topology declaration shared across all ranks.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TopologyDecl {
        pub groups: BTreeMap<String, u32>,
    }

    /// Declaration of a caller-supplied runtime scalar dimension with a static upper bound.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VarDecl {
        pub max: u64,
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

    /// Group-sharded slice rule attached to a bound weight tensor.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightShard {
        pub group: String,
        pub axis: ShardAxis,
    }

    /// Inclusive runtime shape interval selecting a launch specialization (`min <= var <= max`).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenRange {
        pub var: String,
        pub min: u64,
        pub max: u64,
    }

    /// Raw `when` dispatch range specification (`min <= var <= max`).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenSpec {
        pub var: String,
        pub min: U64Spec,
        pub max: U64Spec,
    }

    /// One inclusive shape tile entry for [`RecipeTransform::TileWhen`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenTileEntry {
        pub min: u64,
        pub max: u64,
        pub source: CandidateSource,
    }

    /// Complete deterministic shared-arena layout for all `BufferKind::Workspace` buffers in a graph.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkspacePlan {
        pub total_arena_bytes: u64,
        pub unshared_total_bytes: u64,
        pub slots: BTreeMap<String, WorkspaceSlot>,
    }
    impl WorkspacePlan {
        /// Bytes saved by lifetime-based workspace sharing compared to separate allocations.
        pub fn saved_bytes(&self) -> u64;
    }

    /// Packed byte range assigned to one `BufferKind::Workspace` inside the shared workspace arena.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkspaceSlot {
        pub offset_bytes: u64,
        pub size_bytes: u64,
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

    /// Lifecycle and ownership kind of a declared GPU/host buffer.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum BufferKind {
        Input {
            fill: Option<InputRole>,
        },
        Output {
            role: Option<OutputRole>,
        },
        InOut,
        Weight {
            bind: Option<WeightBind>,
        },
        Source {
            bind: WeightBind,
        },
        Workspace,
        Carry,
        Peer {
            group: String,
        },
    }

    /// Actual argument bound to an op parameter at a program call site.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CallArg {
        Buffer {
            name: String,
            byte_offset: ScalarExpr,
        },
        State {
            name: String,
            byte_offset: ScalarExpr,
        },
        Scalar(ScalarExpr),
    }

    /// Declarative source of a [`Candidate`] inside a [`StepRecipe`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CandidateSource {
        Inline(Box<Candidate>),
        File {
            candidate_path: String,
        },
        Baseline {
            use_baseline: bool,
        },
    }

    /// Target location in a [`StepGraph`] replaced by a [`Candidate`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CandidateTarget {
        Op(String),
        CallSpan {
            program: String,
            start: usize,
            end: usize,
            op_name: String,
            params: Vec<OpParam>,
            args: BTreeMap<String, CallArg>,
        },
    }

    /// Compound arithmetic operators in [`ExprSpec`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CompoundExprSpec {
        CeilDiv(Box<ExprSpec>, U64Spec),
        Mul(Box<ExprSpec>, U64Spec),
        Add(Box<ExprSpec>, U64Spec),
        Clamp {
            expr: Box<ExprSpec>,
            start: U64Spec,
            len: U64Spec,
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

    /// Explicit runtime blame categories across all `makos` crates.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ErrorCategory {
        Verify,
        KernelArtifact,
        WeightArtifact,
        CallerApi,
        CudaDriver,
    }

    /// Closed arithmetic expression specification supporting constant folding and runtime `var:` refs.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ExprSpec {
        Literal(u64),
        Ref(String),
        Compound(CompoundExprSpec),
    }

    /// Built-in external library operations with no stable bare-cubin ABI.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ExternOp {
        CublasLtGemm {
            trans_a: bool,
            trans_b: bool,
            accumulate: bool,
        },
        NcclAllReduce {
            group: String,
        },
        NcclAllGather {
            group: String,
        },
        NcclReduceScatter {
            group: String,
        },
        NcclAllToAll {
            group: String,
        },
    }
    impl ExternOp {
        /// Returns the topology group name if this external op is a cross-GPU collective.
        pub fn collective_group(&self) -> Option<&str>;
    }

    /// Raw external library target (`extern = { kind = "...", ... }`).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ExternSpec {
        CublasLtGemm {
            trans_a: bool,
            trans_b: bool,
            accumulate: bool,
        },
        NcclAllReduce {
            group: String,
        },
        NcclAllGather {
            group: String,
        },
        NcclReduceScatter {
            group: String,
        },
        NcclAllToAll {
            group: String,
        },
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

    /// Argument passed to a single GPU kernel launch.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum LaunchArg {
        Param {
            name: String,
            byte_offset: ScalarExpr,
        },
        Scratch {
            name: String,
            byte_offset: ScalarExpr,
        },
        Scalar {
            expr: ScalarExpr,
            dtype: DType,
        },
        Pack(PackStruct),
        TensorMap(TensorMapDecl),
    }
    impl LaunchArg {
        /// Convenience constructor for a 32-bit unsigned scalar launch argument.
        pub fn scalar_u32(expr: ScalarExpr) -> Self;
        /// Convenience constructor for a 32-bit signed scalar launch argument.
        pub fn scalar_i32(expr: ScalarExpr) -> Self;
        /// Convenience constructor for a 64-bit unsigned scalar launch argument.
        pub fn scalar_u64(expr: ScalarExpr) -> Self;
        /// Convenience constructor for a constant IEEE-754 `f32` scalar launch argument.
        pub fn const_f32(value: f32) -> Self;
    }

    /// Raw launch argument specification supporting both compact shorthands and structured tables.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum LaunchArgSpec {
        Shorthand(String),
        Structured(StructuredLaunchArgSpec),
    }

    /// Target executable of a single GPU launch.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum LaunchTarget {
        Kernel {
            module: String,
            entry: String,
        },
        Extern(ExternOp),
    }

    /// Binary format of an offline-compiled device module artifact.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ModuleKind {
        Cubin,
        NvFatbin,
    }

    /// Semantic output buffer role projected by the model-agnostic serving/CLI driver.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum OutputRole {
        Logits,
        SampledTokens,
        Logprobs,
        Custom(String),
    }

    /// Access direction of an op parameter.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ParamAccess {
        In,
        Out,
        InOut,
    }
    impl ParamAccess {
        /// Returns `true` if this parameter writes to its bound resource.
        pub const fn is_write(self) -> bool;
        /// Returns `true` if this parameter reads from its bound resource.
        pub const fn is_read(self) -> bool;
    }

    /// Type category of an op formal parameter.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ParamKind {
        Buffer {
            dtype: DType,
        },
        State,
        Scalar {
            dtype: DType,
        },
    }

    /// Argument binding rule for a fused call produced by [`RecipeTransform::FusePattern`].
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

    /// Execution phase of a declared program.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ProgramKind {
        Step {
            graph_capture: bool,
            batch_role: Option<BatchRole>,
        },
        Derive,
        Once,
    }

    /// Provenance metadata recording how a candidate kernel artifact was produced.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ProvenanceKind {
        Authored,
        Mined {
            upstream: String,
            license: String,
            evidence_sha256: String,
        },
    }

    /// Single composable step-graph optimization transform.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum RecipeTransform {
        ReplaceOp {
            op: String,
            source: CandidateSource,
        },
        TileWhen {
            op: String,
            var: String,
            tiles: Vec<WhenTileEntry>,
        },
        FusePattern(Box<FusePatternSpec>),
        ParallelLanes {
            program: String,
            lane_assignments: BTreeMap<usize, u32>,
            auto_derive_after: bool,
        },
        SetPdl {
            op: Option<String>,
            launch_index: Option<usize>,
            enable: bool,
        },
    }

    /// Provenance of the active [`VerifiedStepGraph`] selected by a resolved profile.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub enum ResolvedGraphSource {
        PackageDefault,
        File(PathBuf),
    }

    /// Closed arithmetic expression language for launch grids, shared memory, offsets, and sizes.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ScalarExpr {
        Const(u64),
        Var(String),
        CeilDiv(Box<ScalarExpr>, u64),
        Mul(Box<ScalarExpr>, u64),
        Add(Box<ScalarExpr>, u64),
        Clamp {
            expr: Box<ScalarExpr>,
            start: u64,
            len: u64,
        },
    }
    impl ScalarExpr {
        /// Convenience constructor for `ScalarExpr::Const`.
        pub fn constant(v: u64) -> Self;
        /// Convenience constructor for `ScalarExpr::Var`.
        pub fn var(name: impl Into<String>) -> Self;
        /// Convenience constructor for `ceil_div(self, divisor)`.
        pub fn ceil_div(self, divisor: u64) -> Self;
        /// Convenience constructor for `mul(self, factor)`.
        pub fn mul_const(self, factor: u64) -> Self;
        /// Convenience constructor for `add(self, offset)`.
        pub fn add_const(self, offset: u64) -> Self;
        /// Convenience constructor for `clamp(self, start, len)` mapping into `[0, len]`.
        pub fn clamp(self, start: u64, len: u64) -> Self;
        /// Returns `true` when this expression contains no dynamic `var` references.
        pub fn is_const(&self) -> bool;
        /// Collects all dynamic `var` names referenced by this expression.
        pub fn collect_vars(&self, out: &mut BTreeSet<String>);
        /// Evaluates this expression against concrete runtime variable bindings.
        pub fn eval(&self, vars: &BTreeMap<String, u64>) -> Result<u64, String>;
        /// Evaluates the tight static upper bound using each declared variable's `max`.
        pub fn max_bound(&self, var_decls: &BTreeMap<String, VarDecl>) -> Result<u64, String>;
        /// Evaluates the tight static lower bound using per-var lower bounds (defaulting to `1`
        /// for every declared runtime var unless overridden in `var_mins`, e.g., from `when.min`).
        pub fn min_bound(&self, var_decls: &BTreeMap<String, VarDecl>, var_mins: &BTreeMap<String, u64>) -> Result<u64, String>;
    }

    /// Sharding axis for a bound weight tensor.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ShardAxis {
        Row,
        Col,
    }

    /// Opaque byte-level persistent state layout kind declared in a `StepGraph`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum StateKind {
        Paged {
            bytes_per_token: u64,
            tokens_per_page: u32,
        },
        PerSeq {
            bytes_per_seq: u64,
        },
        Fixed {
            bytes: u64,
        },
    }

    /// Distributed sharding mode referencing a topology group.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum StateShardDecl {
        ByPosition {
            group: String,
        },
        ByHeads {
            group: String,
            segments: u32,
        },
    }

    /// Structured launch argument covering 100% of [`crate::ir::LaunchArg`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum StructuredLaunchArgSpec {
        Param(OffsetResourceArgSpec),
        Scratch(OffsetResourceArgSpec),
        Scalar(ScalarArgSpec),
        Pack(PackArgSpec),
        Tensormap(TensorMapArgSpec),
    }

    /// TMA swizzle pattern for `cuTensorMapEncodeTiled`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum SwizzleMode {
        None,
        B32,
        B64,
        B128,
    }

    /// Underlying memory base for a TMA `CUtensorMap` descriptor.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum TensorMapBase {
        Param(String),
        Scratch(String),
    }

    /// Compile-time unsigned constant literal or `"const:<name>"` reference.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum U64Spec {
        Literal(u64),
        Ref(String),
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

    /// Byte alignment enforced for every packed workspace slice (satisfies TMA 16B and coalesced 256B loads).
    pub const WORKSPACE_ALIGNMENT_BYTES: u64 = 256u64;

    /// Extracts a standalone [`Candidate`] representing `op_name`'s current implementation inside
    /// `base` (useful for combining the existing baseline implementation with new candidates inside
    /// `tile_op_when`).
    pub fn baseline_candidate_for_op(base: &StepGraph, op_name: &str) -> Result<Candidate, VerifyErrors>;

    /// Compiles `recipe` onto `base`, enforcing strict `swap_graph` compatibility and running
    /// single-pass static verification on the resulting graph.
    pub fn compile_recipe(base: &StepGraph, recipe: &StepRecipe, base_dir: Option<&Path>) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Loads and parses an [`OpManifest`] from a `.toml` or `.json` file on disk.
    pub fn load_op_manifest(path: &Path) -> Result<OpManifest, Diagnostic>;

    /// Loads a [`StepRecipe`] from a `.toml` or `.json` file on disk.
    pub fn load_recipe_file(path: &Path) -> Result<StepRecipe, Diagnostic>;

    /// Parses an [`OpManifest`] from JSON with strict unknown-field rejection.
    pub fn parse_op_manifest_json(raw: &str, subject: &str) -> Result<OpManifest, Diagnostic>;

    /// Parses an [`OpManifest`] from TOML with strict unknown-field rejection.
    pub fn parse_op_manifest_toml(raw: &str, subject: &str) -> Result<OpManifest, Diagnostic>;

    /// Parses a raw TOML profile string with strict unknown-field and closed-tier-key rejection.
    pub fn parse_profile_str(raw_toml: &str, subject: &str) -> Result<ProfileManifest, Diagnostic>;

    /// Parses a [`StepRecipe`] from JSON text.
    pub fn parse_recipe_json(raw: &str, subject: &str) -> Result<StepRecipe, Diagnostic>;

    /// Parses a [`StepRecipe`] from TOML text.
    pub fn parse_recipe_toml(raw: &str, subject: &str) -> Result<StepRecipe, Diagnostic>;

    /// Computes a deterministic, multi-lane-safe shared-arena [`WorkspacePlan`] for `verified`.
    pub fn plan_workspace_reuse(verified: &VerifiedStepGraph) -> WorkspacePlan;

    /// Resolves `profile_path` and its inheritance chain against `expected_package_id` and
    /// `default_graph`, collecting all static violations in a single pass.
    pub fn resolve_profile(profile_path: &Path, expected_package_id: &str, default_graph: &StepGraph) -> Result<ResolvedProfile, VerifyErrors>;

    /// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
    pub fn sha256_hex(bytes: &[u8]) -> String;

    /// Splices a [`Candidate`] and runs full static verification on the resulting graph.
    pub fn splice_and_verify(base: &StepGraph, candidate: &Candidate) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Splices a single [`Candidate`] into a clone of `base`, merging modules and pruning
    /// any modules or ops orphaned by the replacement.
    pub fn splice_candidate(base: &StepGraph, candidate: &Candidate) -> Result<StepGraph, VerifyErrors>;

    /// Tiles an op across `when` intervals and runs full static verification.
    pub fn tile_and_verify(base: &StepGraph, op_name: &str, var: &str, tiles: &[(u64, u64, Candidate)]) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Combines multiple `(min, max, Candidate)` tiles over `var` into a single `when`-tiled
    /// implementation on `op_name`.
    pub fn tile_op_when(base: &StepGraph, op_name: &str, var: &str, tiles: &[(u64, u64, Candidate)]) -> Result<StepGraph, VerifyErrors>;

    /// Runs exhaustive single-pass static verification over `graph`, collecting every error
    /// rather than stopping at the first failure.
    pub fn verify(graph: StepGraph) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Checks purely on CPU that `candidate` preserves every `swap_graph` invariant relative to `base`:
    /// identical `topology`, `states`, resident `Weight`/`Source`/`Carry` buffers, and `Derive`/`Once`
    /// programs (including their referenced ops and modules).
    pub fn verify_swap_graph_compatible_cpu(base: &StepGraph, candidate: &StepGraph) -> Result<(), VerifyErrors>;

    /// Writes a deterministic `.safetensors` file to `path` (used by tests and fixture generators).
    pub fn write_safetensors(path: impl AsRef<Path>, tensors: &BTreeMap<String, (DType, Vec<u64>, Vec<u8>)>) -> Result<(), Diagnostic>;
}

/// Model-package trait contract, step batch I/O types, role projection, and state pool
/// layout specifications.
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
        /// Opaque byte-level persistent state specifications (`Paged`, `PerSeq`, `Fixed`).
        fn state_specs(&self) -> Vec<StateSpec>;
        /// Declarative checkpoint weight binding and load-time source plan.
        fn weight_plan(&self) -> WeightPlan;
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
    /// [`VerifiedStepGraph`].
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
        /// from `verified`, collecting all projection errors in a single pass.
        pub fn from_verified(verified: &VerifiedStepGraph, max_context_tokens: usize, tool_parser_hint: Option<String>) -> Result<Self, RoleBindingErrors>;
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

    /// Projected compute program discovered from a verified graph, including the exact subset
    /// of semantic roles and capabilities exercised by this program.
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

    /// Single-pass collection of all projection diagnostics discovered on a [`VerifiedStepGraph`].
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
    }
    impl StepInputs {
        /// Clears all variables and input buffer payloads while retaining allocations.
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

    /// Complete weight and load-time source plan derived from or paired with a model's `StepGraph`.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightPlan {
        pub weights: BTreeMap<String, WeightSpec>,
        pub sources: BTreeMap<String, WeightSpec>,
    }
    impl WeightPlan {
        /// Derives the canonical [`WeightPlan`] directly from a [`VerifiedStepGraph`],
        /// keeping the execution graph as the single source of truth.
        pub fn from_verified(verified: &VerifiedStepGraph) -> Self;
    }

    /// Declarative specification of one resident weight or load-time source buffer.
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
    // traits: Clone, Debug, Display, Eq, PartialEq, Serialize, Deserialize, Send, Sync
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

    /// Errors reported when a [`VerifiedStepGraph`] lacks required driver roles or has ambiguous duplicates.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum RoleBindingError {
        InvalidMaxContextTokens {
            actual: usize,
        },
        DuplicateInputRole {
            role: InputRole,
            first_buffer: String,
            second_buffer: String,
        },
        DuplicateOutputRole {
            role: OutputRole,
            first_buffer: String,
            second_buffer: String,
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
        Fixed {
            name: String,
            bytes: u64,
        },
    }
    impl StateSpec {
        /// Returns the declared state identifier.
        pub fn name(&self) -> &str;
        /// Validates that dimensions are non-zero and do not overflow 64-bit byte counts.
        pub fn validate(&self) -> Result<(), PoolError>;
        /// Returns bytes per page for [`StateSpec::Paged`], or `None` for non-paged states.
        pub fn bytes_per_page(&self) -> Result<Option<u64>, PoolError>;
        /// Returns the unit payload byte size (one page for `Paged`, one slot for `PerSeq`,
        /// or the full blob size for `Fixed`).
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

    /// Builds a [`StateDecl`] from a [`StateSpec`] so model packages declare state layouts once
    /// and reuse them directly in `StepBuilder::state(...)`.
    pub fn state_spec_to_decl(spec: &StateSpec, export: bool) -> StateDecl;

    /// Converts a pure-CPU [`StateSpec`] into its matching [`StateKind`].
    pub fn state_spec_to_kind(spec: &StateSpec) -> StateKind;

    /// Derives canonical sorted [`StateSpec`] descriptors directly from a [`StepGraph`]'s `states`.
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
        /// Creates a new empty incremental detokenizer.
        pub fn new(tokenizer: Arc<Tokenizer>, skip_special_tokens: bool) -> Self;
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
        /// Constructs a [`TextFrontend`] directly from an in-memory tokenizer and template config.
        pub fn from_parts(tokenizer: Tokenizer, config: ChatTemplateConfig) -> Result<Self, ServeError>;
        /// Default sampling hyperparameters loaded from `generation_config.json` (if any).
        pub fn default_sampling(&self) -> DefaultSampling;
        /// Returns a cloned handle to the underlying tokenizer.
        pub fn tokenizer(&self) -> Arc<Tokenizer>;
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
        /// Renders a chat conversation, tokenizes it, and optionally computes exact
        /// [`History::Boundary`] offsets for completed prior assistant turns when
        /// `compute_turn_boundaries` is enabled (required only by engines carrying `PerSeq` state).
        pub fn render_chat(&self, messages: &[ChatMessage], tools: Option<&[Tool]>, add_generation_prompt: bool, continue_final_message: bool, extra_kwargs: &BTreeMap<String, JsonValue>, compute_turn_boundaries: bool) -> Result<RenderedChat, ServeError>;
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
        /// Returns the HTTP status code associated with this error.
        pub fn status_code(&self) -> StatusCode;
        /// Converts this error into an OpenAI-compatible JSON [`ErrorResponse`].
        pub fn to_error_response(&self) -> ErrorResponse;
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
