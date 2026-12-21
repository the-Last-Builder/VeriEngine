// AUTO-GENERATED PUBLIC INTERFACE HEADER for `verikernel` (`verikernel/dsl`) — DO NOT EDIT MANUALLY.
// Regenerate via `python3 verikernel/dsl/gen_dsl_api.py write`.
// Verified byte-for-byte in CI by `verikernel/scripts/audit-tcb.sh` against `rustdoc` JSON.
//
// Production lifetime-branded typed PTX authoring API for NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`).
// Every exported type, field, variant, trait summary, and method signature is extracted
// directly from `rustdoc` JSON with all implementation bodies stripped.

// ============================================================================
// 1. Entry Points, Launch & Submissions
// ============================================================================

/// Open a fresh physical owner together with the approved interface. Freezing
/// never runs the math body again or translates through textual PTX.
pub fn build<'a, F: Function>(op: &Frozen<F>, launch: impl Into<LaunchConfig<'a>>, author: impl for<'k> FnOnce(&mut Kernel<'k>, F::Op<'k>) -> Result<()>) -> Result<Submission>;

/// Author a standalone typed PTX kernel without a frozen operator contract,
/// lowering directly to canonical PTX preview bytes for simulation or assembly.
pub fn build_unverified<'a>(launch: impl Into<LaunchConfig<'a>>, author: impl for<'k> FnOnce(&mut Kernel<'k>) -> Result<()>) -> Result<PtxPreview>;

/// The entry name is an external symbol, never a buffer or formula lookup key.
// traits: Clone, Copy, Debug, Send, Sync
pub struct Launch<'a> {
    /// PTX `.visible .entry` symbol name.
    pub entry: &'a str,
    /// Target Hopper or Blackwell architecture.
    pub target: TargetArch,
    /// Static 3D CTA grid dimensions.
    pub grid: [u64; 3],
    /// Static 3D CTA thread-block dimensions.
    pub block: [u32; 3],
}
impl<'a> Launch<'a> {
    /// Construct a single-CTA, single-thread launch configuration.
    pub fn scalar(entry: &'a str, target: TargetArch) -> Self;
    /// Promote to a [`LaunchConfig`] with symbolic grid expressions.
    pub fn with_symbolic_grid(self, grid: [DimExpr; 3]) -> LaunchConfig<'a>;
    /// Promote to a [`LaunchConfig`] with a dynamic shared-memory reservation.
    pub fn with_dynamic_smem(self, bytes: u32) -> LaunchConfig<'a>;
    /// Promote to a [`LaunchConfig`] with an explicit `.maxnreg` bound.
    pub fn with_maxnreg(self, regs: u32) -> LaunchConfig<'a>;
}

/// Full launch configuration supporting symbolic `DimExpr` grid extents,
/// dynamic shared-memory reservations (`> 48 KiB`), and `.maxnreg` bounds.
// traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
pub struct LaunchConfig<'a> {
    /// PTX `.visible .entry` symbol name.
    pub entry: &'a str,
    /// Target Hopper or Blackwell architecture.
    pub target: TargetArch,
    /// Symbolic or constant 3D CTA grid dimensions.
    pub grid: [DimExpr; 3],
    /// Static 3D CTA thread-block dimensions.
    pub block: [u32; 3],
    /// Dynamic shared-memory reservation in bytes.
    pub dynamic_smem_bytes: u32,
    /// Optional `.maxnreg` per-thread register cap.
    pub maxnreg: Option<u32>,
}
impl<'a> LaunchConfig<'a> {
    /// Construct a launch configuration with zero dynamic shared memory and no `.maxnreg`.
    pub fn new(entry: &'a str, target: TargetArch, grid: [DimExpr; 3], block: [u32; 3]) -> Self;
    /// Replace the 3D grid expressions.
    pub fn with_grid(self, grid: [DimExpr; 3]) -> Self;
    /// Set the dynamic shared-memory reservation in bytes.
    pub fn with_dynamic_smem(self, bytes: u32) -> Self;
    /// Set the `.maxnreg` per-thread register cap.
    pub fn with_maxnreg(self, regs: u32) -> Self;
}
impl<'a> From<Launch<'a>> for LaunchConfig<'a> {}

/// An immutable submission. No process identity or handle escapes the builder.
// traits: Send, Sync
pub struct Submission { /* opaque */ }
impl Submission {
    /// S, P and L respectively. Approve S independently of the kernel author.
    pub fn frames(&self) -> (&[u8], &[u8], &[u8]);
    /// Borrow untrusted advisory observations, scoped observations, and `ReadsFrom`
    /// hints attached during authoring. Use [`Submission::with_hints`] or
    /// [`Submission::hints_bytes`] to also include attached `Track` invariant DAGs.
    pub fn hints(&self) -> Hints<'_>;
    /// Borrow the complete 3-primitive [`Hints`] envelope (including all attached
    /// [`Track`] invariant DAGs) for the duration of `use_hints`.
    pub fn with_hints<R>(&self, use_hints: impl FnOnce(&Hints<'_>) -> R) -> R;
    /// Clone all attached 3-primitive advisory hints into an owned [`OwnedHints`] value.
    pub fn owned_hints(&self) -> OwnedHints;
    /// Freeze all attached 3-primitive advisory hints into canonical `'H'` v1 wire bytes
    /// suitable for passing to `verikernel verify --hints` or `verikernel package --hints`.
    pub fn hints_bytes(&self) -> Result<Vec<u8>>;
    /// Lower and encode the submission's canonical PTX preview bytes.
    /// Preview bytes are unverified and must not bypass formal verification.
    pub fn ptx_bytes(&self) -> Result<Vec<u8>>;
}

/// Unverified canonical PTX preview emitted from a standalone kernel opening.
/// Preview bytes carry no verification proof and cannot bypass formal checking.
// traits: Clone, Debug, Eq, PartialEq, Send, Sync
pub struct PtxPreview { /* opaque */ }
impl PtxPreview {
    /// Canonical PTX bytes emitted by the verified structural encoder.
    pub fn ptx_bytes(&self) -> &[u8];
    /// Canonical PTX text emitted by the verified structural encoder.
    pub fn ptx_text(&self) -> &str;
    /// Total static `.shared` footprint in bytes, including inter-array padding.
    pub fn static_smem_bytes(&self) -> u32;
    /// Dynamic `.extern .shared` reservation in bytes.
    pub fn dynamic_smem_bytes(&self) -> u32;
}

/// Construction errors are local to the author. They are not counterexamples.
// traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
pub enum Error {
    /// Register bank, shared-memory, nesting, or index capacity exceeded.
    Capacity,
    /// Operand or register referenced outside its active lexical scope.
    OutOfScope,
    /// Loop induction step must be strictly positive.
    ZeroStep,
    /// Warp shuffle butterfly lane offset must be in `0..32`.
    InvalidShuffleOffset(u32),
    /// Hopper WGMMA instruction requires `TargetArch::Sm90a`.
    UnsupportedWgmmaTarget(TargetArch),
    /// `setmaxnreg` requires `TargetArch::Sm90a` or `TargetArch::Sm120a`.
    UnsupportedSetMaxNRegTarget(TargetArch),
    /// WGMMA accumulator slot count must be a multiple of 4 in `4..=128`.
    InvalidWgmmaSlots(usize),
    /// WGMMA pending group bound must be in `0..=7`.
    InvalidWgmmaPending(u32),
    /// Register budget must be a multiple of 8 in the architecture range.
    InvalidMaxNReg(u32),
    /// Launch grid expression contains a zero divisor.
    InvalidGridExpr,
    /// Shared-memory alignment must be a power of two in `16..=1024`.
    InvalidSharedAlignment(u32),
    /// Only one `.extern .shared` arena may be declared per kernel.
    DuplicateExternShared,
    /// Multi-slot `mbarrier` ring requires at least two pipeline stages.
    InvalidRingStages(u32),
    /// WGMMA shared descriptors do not support `SwizzleKind::Pad16B`.
    UnsupportedWgmmaSwizzle(SwizzleKind),
    /// WGMMA descriptor byte delta must be a multiple of 16 bytes.
    UnalignedDescriptorOffset(u32),
    /// Swizzled shared-memory row stride violates alignment requirements.
    InvalidSwizzleStride(u32),
    /// Multi-output instruction named the same destination register twice.
    DuplicateDestination,
    /// Shared-memory declarations are allowed only at top-level kernel scope.
    NestedSharedDeclaration,
    /// Tensor-map declarations are allowed only at top-level kernel scope.
    NestedTensorMapDeclaration,
    /// Standalone parameter declarations are allowed only at top-level kernel scope.
    NestedParamDeclaration,
    /// Tensor-map rank, box dimensions, or element strides are out of range.
    InvalidTensorMapShape,
    /// Peer pointer table must name at least one rank.
    InvalidRankCount(u32),
    /// Static shared barrier region is smaller than 8 bytes.
    ShortBarrierRegion,
    /// Barrier expected arrival count must be in `1..(1 << 20)`.
    InvalidArrivalCount(u32),
    /// Barrier transaction byte count must be below `1 << 20`.
    InvalidTransactionSize(u32),
    /// Immediate barrier parity must be `0` or `1`.
    InvalidParity(u32),
    /// Bulk async wait group bound must be in `0..=7`.
    InvalidBulkPending(u32),
    /// Shared-memory region or slice size must be nonzero.
    EmptySharedRegion,
    /// Loop carry registers are aliased, invalid, or mismatched at backedge.
    InvalidLoopState,
    /// Branch-carried state registers are aliased or mismatched at arm exit.
    InvalidBranchState,
    /// Attempted to overwrite a register declared outside the current loop.
    LoopInvariant,
    /// Observation hint targeted a nested or non-top-level definition.
    NestedObservation,
    /// Scalar parameter binding or dtype is unsupported by the contract ABI.
    ScalarParameters,
    /// Standalone named parameter called inside an `OpSpec`-bound kernel.
    OpBoundAbi,
    /// Parameter name is not a valid unique PTX identifier.
    InvalidParamName,
    /// Pointer parameter storage must be F32, BF16, U32, I32 or U64.
    UnsupportedPointerStorage(Storage),
    /// Operator math-interface projection failed.
    Projection(Error),
    /// Read of a register definition that was overwritten by a later write.
    Superseded {
        /// Site index of the stale definition.
        definition: u32,
        /// Site index of the overwriting definition.
        replacement: u32,
    },
    /// Failed to encode or decode the frozen operator specification frame.
    Contract(WireError),
    /// Failed to encode or decode the frozen kernel program frame.
    Program(WireError),
    /// Failed to encode or decode the frozen launch metadata frame.
    Launch(WireError),
    /// Failed to encode the canonical advisory hints frame.
    Hints(WireError),
    /// Failed to lower or encode canonical PTX bytes.
    Emit(EmitError),
}

/// Result alias using the local construction [`Error`].
pub type Result<T> = Result<T, Error>;

// ============================================================================
// 2. Typed Kernel Builder, Control Flow & Observations
// ============================================================================

/// Typed PTX with structured control flow. Hints never mutate the physical body.
// traits: Send, Sync
pub struct Kernel<'k> { /* opaque */ }
impl<'k> Kernel<'k> {
    /// Append a tensor-map parameter after the ordinary arguments. Axis order is
    /// descriptor order. This checks field ranges, not layout, alignment, bounds
    /// or whether a particular hardware descriptor can realize the requested tile.
    pub fn tensor_map<A, D, const R: usize>(&mut self, port: Port<'k, A, D, R>, box_dims: [u32; R], elem_strides: [u32; R], swizzle: SwizzleKind, oob_zero: bool) -> Result<TensorMap<'k, R>>;
    /// Declare a 2D unit-stride swizzled TMA tensor-map parameter.
    pub fn tensor_map_2d<A, D>(&mut self, port: Port<'k, A, D, 2>, box_dims: [u32; 2], swizzle: SwizzleKind, oob_zero: bool) -> Result<TensorMap<'k, 2>>;
    /// Declare a named by-value TMA tensor-map parameter in a standalone
    /// `build_unverified` kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_tensor_map<const R: usize>(&mut self, name: &str, box_dims: [u32; R], elem_strides: [u32; R], swizzle: SwizzleKind, oob_zero: bool) -> Result<TensorMap<'k, R>>;
    /// Materialize the address of the descriptor parameter, not its first word.
    pub fn ld_param_tensor_map<const R: usize>(&mut self, dst: Reg<'k, Reg64>, map: TensorMap<'k, R>) -> Result<TensorDescriptor<'k, R>>;
    /// Issue a TMA global-to-shared bulk tensor copy (`cp.async.bulk.tensor`).
    pub fn tma_load_g2s<const R: usize>(&mut self, dst: Def<'k, Reg32>, desc: TensorDescriptor<'k, R>, coords: [Def<'k, Reg32>; R], barrier: impl Into<Mbarrier<'k>>) -> Result<()>;
    /// Issue a TMA shared-to-global bulk tensor store (`cp.async.bulk.tensor`).
    pub fn tma_store_s2g<const R: usize>(&mut self, desc: TensorDescriptor<'k, R>, coords: [Def<'k, Reg32>; R], src: Def<'k, Reg32>) -> Result<()>;
    /// Commit prior bulk async shared-to-global stores (`cp.async.bulk.commit_group`).
    pub fn bulk_commit_group(&mut self) -> Result<()>;
    /// Wait until at most `max_pending` committed bulk async groups remain.
    pub fn bulk_wait_group(&mut self, max_pending: u32) -> Result<()>;
    /// Wait only for source reads, not completion of destination writes.
    pub fn bulk_wait_group_read(&mut self, max_pending: u32) -> Result<()>;
    /// Initialize an `mbarrier` object with `expected_arrivals`.
    pub fn mbarrier_init(&mut self, target: impl Into<Mbarrier<'k>>, expected_arrivals: u32) -> Result<()>;
    /// Release initialized `mbarrier` state across the cluster (`fence.mbarrier_init.release.cluster`).
    pub fn fence_mbarrier_init_release_cluster(&mut self) -> Result<()>;
    /// Arrive at an `mbarrier` while funding `tx_bytes` of expected async transfer bytes.
    pub fn mbarrier_arrive_expect_tx(&mut self, target: impl Into<Mbarrier<'k>>, tx_bytes: u32) -> Result<()>;
    /// Signal a single thread arrival on an `mbarrier` (`mbarrier.arrive`).
    pub fn mbarrier_arrive(&mut self, target: impl Into<Mbarrier<'k>>) -> Result<()>;
    /// Lowering retries `try_wait.parity` until the returned predicate is true.
    pub fn mbarrier_wait_parity(&mut self, dst: Reg<'k, Pred>, target: impl Into<Mbarrier<'k>>, parity: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Pred>>;
    /// Load a 32-bit unsigned word from global memory (`ld.global.u32`).
    pub fn ld_global_u32(&mut self, dst: Reg<'k, Reg32>, addr: Def<'k, Reg64>) -> Result<Def<'k, Reg32>>;
    /// Store a 32-bit unsigned word to global memory (`st.global.u32`).
    pub fn st_global_u32(&mut self, addr: Def<'k, Reg64>, value: Def<'k, Reg32>) -> Result<()>;
    /// Load a 64-bit unsigned word, such as one peer base address, from
    /// global memory (`ld.global.u64`).
    pub fn ld_global_u64(&mut self, dst: Reg<'k, Reg64>, addr: Def<'k, Reg64>) -> Result<Def<'k, Reg64>>;
    /// Perform one system-scope acquire load of a 32-bit mailbox word
    /// (`ld.acquire.sys.global.u32`). It neither polls nor waits for a value.
    pub fn ld_acquire_sys_global_u32(&mut self, dst: Reg<'k, Reg32>, addr: Def<'k, Reg64>) -> Result<Def<'k, Reg32>>;
    /// Perform one system-scope release store of a 32-bit mailbox word
    /// (`st.release.sys.global.u32`).
    pub fn st_release_sys_global_u32(&mut self, addr: Def<'k, Reg64>, value: Def<'k, Reg32>) -> Result<()>;
    /// Approximate the reciprocal square root with `rsqrt.approx.ftz.f32`.
    pub fn rsqrt_approx_ftz_f32(&mut self, dst: Reg<'k, RegF32>, src: Def<'k, RegF32>) -> Result<Def<'k, RegF32>>;
    /// Append a `.u64` peer pointer table parameter after the ordinary
    /// arguments and load its address. The table holds `rank_count`
    /// little-endian 64-bit base addresses of symmetric copies of the
    /// buffer behind `port`; it is not that buffer.
    pub fn peer_ptr_table<A, D, const R: usize>(&mut self, dst: Reg<'k, Reg64>, port: Port<'k, A, D, R>, rank_count: u32) -> Result<Def<'k, Reg64>>;
    /// Declare and load a named peer pointer table parameter in a standalone
    /// `build_unverified` kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_peer_ptr_table(&mut self, dst: Reg<'k, Reg64>, name: &str, rank_count: u32) -> Result<Def<'k, Reg64>>;
    /// Observe an F32 definition for top-level `represents` or scoped
    /// (`represents_point`, `represents_symbolic`, `represents_prefix`) hints.
    /// Top-level `represents` on a nested definition fails finalization with
    /// `NestedObservation`; scoped variants work across `TopLevel`, `LoopHeader`,
    /// and `LoopBody`.
    pub fn hint(&mut self, result: Def<'k, RegF32>) -> Hint<'_, 'k>;
    /// Capture the static `(statement, scope)` handle of the most recently emitted
    /// statement in the active top-level, loop, or `warpgroup_specialize` scope.
    pub fn hint_site(&self) -> Result<HintSite<'k>>;
    /// Attach an advisory [`ReadsFrom`] producer-consumer link with affine
    /// generation lag `consumer_gen = generation_stride * producer_gen + generation_offset`.
    /// Emits zero PTX instructions and never mutates the physical body.
    pub fn hint_reads_from(&mut self, consumer: HintSite<'k>, producer: HintSite<'k>, generation_stride: i32, generation_offset: i32);
    /// Attach an advisory [`Track`] loop-header invariant DAG to the enclosing
    /// top-level counted loop. Fails with `OutOfScope` if called outside a loop.
    pub fn hint_track(&mut self, build: impl FnOnce(&mut TrackBuilder<'k>) -> TrackExpr<'k>) -> Result<()>;
    /// Attach an advisory [`Track`] loop-header invariant DAG to the loop
    /// identified by `loop_site` (captured at loop entry or immediately after exit).
    pub fn hint_track_at(&mut self, loop_site: HintSite<'k>, build: impl FnOnce(&mut TrackBuilder<'k>) -> TrackExpr<'k>) -> Result<()>;
    /// Allocate a fresh virtual predicate register in the current scope.
    pub fn pred(&mut self) -> Result<Reg<'k, Pred>>;
    /// Compare two 32-bit unsigned operands with `setp.<op>.u32`.
    pub fn setp_u32(&mut self, dst: Reg<'k, Pred>, op: CmpOp, lhs: Def<'k, Reg32>, rhs: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Pred>>;
    /// Author both arms from the same incoming definitions. Local declarations
    /// stay local; write an incoming register again after the join if either
    /// arm changed it. A failed arm commits neither branch nor its hints.
    pub fn if_else(&mut self, cond: Def<'k, Pred>, then_arm: impl FnOnce(&mut Self) -> Result<()>, else_arm: impl FnOnce(&mut Self) -> Result<()>) -> Result<()>;
    /// Author a single-arm conditional statement with an empty else branch.
    pub fn if_then(&mut self, cond: Def<'k, Pred>, then_arm: impl FnOnce(&mut Self) -> Result<()>) -> Result<()>;
    /// Author a two-arm conditional that carries live U32 and F32 register state
    /// across the join without inserting copies. Both arms receive the same
    /// incoming definitions and must return current definitions of those exact
    /// registers in order. Returned definitions are fresh at the join site.
    pub fn if_else_state<const U: usize, const F: usize>(&mut self, cond: Def<'k, Pred>, (words, floats): LoopState<'k, U, F>, then_arm: impl FnOnce(&mut Self, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>, else_arm: impl FnOnce(&mut Self, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>) -> Result<LoopState<'k, U, F>>;
    /// Author a single-arm conditional that carries live U32 and F32 register
    /// state across the join, preserving incoming definitions when `cond` is false.
    pub fn if_then_state<const U: usize, const F: usize>(&mut self, cond: Def<'k, Pred>, state: LoopState<'k, U, F>, then_arm: impl FnOnce(&mut Self, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>) -> Result<LoopState<'k, U, F>>;
    /// Partition a multi-warpgroup CTA into warpgroup 0 (`producer`) and
    /// remaining warpgroups (`consumer`), passing `wg = tid_x >> 7` to the
    /// consumer callback.
    pub fn warpgroup_specialize(&mut self, tid_x: Def<'k, Reg32>, producer: impl FnOnce(&mut Self) -> Result<()>, consumer: impl FnOnce(&mut Self, Def<'k, Reg32>) -> Result<()>) -> Result<()>;
    /// Author `while iv < limit { body; iv += step; }` once. The step must
    /// be positive; construction does not prove absence of wrap or termination.
    pub fn while_lt_u32<const U: usize, const F: usize>(&mut self, iv: Def<'k, Reg32>, limit: Def<'k, Reg32>, step: u32, (words, floats): LoopState<'k, U, F>, body: impl FnOnce(&mut Self, Def<'k, Reg32>, LoopState<'k, U, F>) -> Result<LoopState<'k, U, F>>) -> Result<(Def<'k, Reg32>, LoopState<'k, U, F>)>;
    /// Allocate a fresh virtual 32-bit unsigned register in the current scope.
    pub fn r(&mut self) -> Result<Reg<'k, Reg32>>;
    /// Allocate a fresh virtual 64-bit unsigned register in the current scope.
    pub fn rd(&mut self) -> Result<Reg<'k, Reg64>>;
    /// Allocate a fresh virtual 32-bit floating-point register in the current scope.
    pub fn f32(&mut self) -> Result<Reg<'k, RegF32>>;
    /// Declare and load a named 64-bit pointer parameter in a standalone
    /// `build_unverified` kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_u64(&mut self, dst: Reg<'k, Reg64>, name: &str) -> Result<Def<'k, Reg64>>;
    /// Declare and load a named 32-bit unsigned scalar parameter in a standalone
    /// kernel opening. Rejected in `OpSpec`-bound `build`.
    pub fn param_u32(&mut self, dst: Reg<'k, Reg32>, name: &str) -> Result<Def<'k, Reg32>>;
    /// Load a 32-bit unsigned scalar parameter (`Storage::U32`) into a 32-bit register.
    pub fn ld_param_u32<A>(&mut self, dst: Reg<'k, Reg32>, port: Port<'k, A, Int, 0>) -> Result<Def<'k, Reg32>>;
    /// Load the global byte address of an F32, BF16, U32 or I32 buffer.
    /// For a table of 64-bit peer addresses, use `peer_ptr_table` or
    /// `param_peer_ptr_table`.
    pub fn ld_param_u64<A, D, const R: usize>(&mut self, dst: Reg<'k, Reg64>, port: Port<'k, A, D, R>) -> Result<Def<'k, Reg64>>;
    /// Read a PTX special register such as thread or CTA coordinates.
    pub fn read_special(&mut self, dst: Reg<'k, Reg32>, reg: SpecialReg) -> Result<Def<'k, Reg32>>;
    /// Copy or materialize a 32-bit unsigned value (`mov.u32`).
    pub fn mov_u32(&mut self, dst: Reg<'k, Reg32>, src: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Reg32>>;
    /// Unsigned 32-bit wrapping addition (`add.u32`).
    pub fn add_u32(&mut self, dst: Reg<'k, Reg32>, a: Def<'k, Reg32>, b: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Reg32>>;
    /// Unsigned 32-bit wrapping subtraction (`sub.u32`).
    pub fn sub_u32(&mut self, dst: Reg<'k, Reg32>, a: Def<'k, Reg32>, b: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Reg32>>;
    /// Low 32 bits of unsigned 32-bit multiplication (`mul.lo.u32`).
    pub fn mul_lo_u32(&mut self, dst: Reg<'k, Reg32>, a: Def<'k, Reg32>, b: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Reg32>>;
    /// Low 32 bits of unsigned multiply-add (`mad.lo.u32`).
    pub fn mad_lo_u32(&mut self, dst: Reg<'k, Reg32>, a: Def<'k, Reg32>, b: impl Into<Source<'k, Reg32>>, c: Def<'k, Reg32>) -> Result<Def<'k, Reg32>>;
    /// Unsigned 32-bit minimum (`min.u32`).
    pub fn min_u32(&mut self, dst: Reg<'k, Reg32>, lhs: Def<'k, Reg32>, rhs: Def<'k, Reg32>) -> Result<Def<'k, Reg32>>;
    /// Select one 32-bit unsigned source using the current predicate (`selp.u32`).
    pub fn selp_u32(&mut self, dst: Reg<'k, Reg32>, when_true: impl Into<Source<'k, Reg32>>, when_false: impl Into<Source<'k, Reg32>>, condition: Def<'k, Pred>) -> Result<Def<'k, Reg32>>;
    /// Shift left, producing zero for counts of 32 or more.
    pub fn shl_b32(&mut self, dst: Reg<'k, Reg32>, src: Def<'k, Reg32>, shift: u32) -> Result<Def<'k, Reg32>>;
    /// Shift right logically, producing zero for counts of 32 or more.
    pub fn shr_u32(&mut self, dst: Reg<'k, Reg32>, src: Def<'k, Reg32>, shift: u32) -> Result<Def<'k, Reg32>>;
    /// Mask a word with an immediate.
    pub fn and_b32(&mut self, dst: Reg<'k, Reg32>, src: Def<'k, Reg32>, mask: u32) -> Result<Def<'k, Reg32>>;
    /// XOR a word with a register or immediate.
    pub fn xor_b32(&mut self, dst: Reg<'k, Reg32>, lhs: Def<'k, Reg32>, rhs: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Reg32>>;
    /// Zero-extend a 32-bit word to a 64-bit register.
    pub fn cvt_u64_u32(&mut self, dst: Reg<'k, Reg64>, src: Def<'k, Reg32>) -> Result<Def<'k, Reg64>>;
    /// Bitwise OR with a 64-bit immediate.
    pub fn or_b64_imm(&mut self, dst: Reg<'k, Reg64>, src: Def<'k, Reg64>, imm64: u64) -> Result<Def<'k, Reg64>>;
    /// Widening unsigned 32x32 to 64-bit multiplication (`mul.wide.u32`).
    pub fn mul_wide_u32(&mut self, dst: Reg<'k, Reg64>, a: Def<'k, Reg32>, b: impl Into<Source<'k, Reg32>>) -> Result<Def<'k, Reg64>>;
    /// Unsigned 64-bit register addition (`add.u64`).
    pub fn add_u64(&mut self, dst: Reg<'k, Reg64>, a: Def<'k, Reg64>, b: Def<'k, Reg64>) -> Result<Def<'k, Reg64>>;
    /// Unsigned 64-bit addition with a 64-bit immediate (`add.u64`).
    pub fn add_u64_imm(&mut self, dst: Reg<'k, Reg64>, a: Def<'k, Reg64>, imm64: u64) -> Result<Def<'k, Reg64>>;
    /// Load a 32-bit floating-point word from global memory (`ld.global.f32`).
    pub fn ld_global_f32(&mut self, dst: Reg<'k, RegF32>, addr: Def<'k, Reg64>) -> Result<Def<'k, RegF32>>;
    /// Store a 32-bit floating-point word to global memory (`st.global.f32`).
    pub fn st_global_f32(&mut self, addr: Def<'k, Reg64>, value: Def<'k, RegF32>) -> Result<()>;
    /// Load a BF16 word at a global byte address and widen it to F32.
    /// The pair defines one observable result.
    pub fn ld_global_bf16_to_f32(&mut self, dst: Reg<'k, RegF32>, addr: Def<'k, Reg64>) -> Result<Def<'k, RegF32>>;
    /// Round an F32 value to BF16 with `cvt.rn.bf16.f32` and store the
    /// resulting word at a global byte address.
    pub fn st_global_f32_as_bf16(&mut self, addr: Def<'k, Reg64>, value: Def<'k, RegF32>) -> Result<()>;
    /// Copy or materialize a 32-bit floating-point value (`mov.f32`).
    pub fn mov_f32(&mut self, dst: Reg<'k, RegF32>, src: impl Into<Source<'k, RegF32>>) -> Result<Def<'k, RegF32>>;
    /// Select one F32 source using the current predicate. Both sources must
    /// be live, even if one will not be selected on any lane.
    pub fn selp_f32(&mut self, dst: Reg<'k, RegF32>, when_true: impl Into<Source<'k, RegF32>>, when_false: Def<'k, RegF32>, condition: Def<'k, Pred>) -> Result<Def<'k, RegF32>>;
    /// Declare a static `.shared .align 16 .b8` array at kernel scope only.
    /// Visible in all subsequent bodies. The aligned footprint, including
    /// inter-array padding, must fit the 48 KiB static (non-opt-in) budget.
    pub fn shared_b8(&mut self, bytes: u32) -> Result<SharedB8<'k>>;
    /// Declare a static `.shared .align <align_bytes> .b8` array at kernel
    /// scope only, where `align_bytes` is a power of two in `16..=1024`.
    pub fn shared_b8_aligned(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedB8<'k>>;
    /// Declare the single `.extern .shared .align <align_bytes> .b8` dynamic
    /// shared-memory region at kernel scope (`> 48 KiB` opt-in capacity up to
    /// the target hardware limit). A second extern declaration is rejected
    /// because PTX aliases multiple `.extern .shared` symbols at offset 0.
    pub fn extern_shared_b8(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedB8<'k>>;
    /// Declare a single `.extern .shared` dynamic byte arena and return a
    /// lifetime-branded sub-allocator for disjoint aligned tiles.
    pub fn shared_arena(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedArena<'k>>;
    /// Compute a canonical swizzled CTA shared-memory address for `(row, col_bytes)`.
    pub fn swizzled_smem_addr(&mut self, dst: Reg<'k, Reg32>, base: Def<'k, Reg32>, row: Def<'k, Reg32>, col_bytes: Def<'k, Reg32>, row_bytes: u32, swizzle: SwizzleKind) -> Result<Def<'k, Reg32>>;
    /// Materialize the region's shared address in a 32-bit register.
    pub fn smem_base(&mut self, dst: Reg<'k, Reg32>, region: SharedB8<'k>) -> Result<Def<'k, Reg32>>;
    /// Pack two F32 definitions into BF16 halves, high operand first.
    pub fn cvt_rn_bf16x2_f32(&mut self, dst: Reg<'k, Reg32>, hi: Def<'k, RegF32>, lo: Def<'k, RegF32>) -> Result<Def<'k, Reg32>>;
    /// Store four m8n8 B16 matrices to shared memory, optionally transposed.
    pub fn stmatrix_x4_b16(&mut self, addr: Def<'k, Reg32>, vals: [Def<'k, Reg32>; 4], trans: bool) -> Result<()>;
    /// Load four m8n8 B16 matrices in destination order, optionally transposed.
    /// The address may alias one of the four distinct destinations.
    pub fn ldmatrix_x4_b16(&mut self, dst: [Reg<'k, Reg32>; 4], addr: Def<'k, Reg32>, trans: bool) -> Result<[Def<'k, Reg32>; 4]>;
    /// Append `bar.sync 0` without checking CTA participation.
    pub fn bar_sync(&mut self) -> Result<()>;
    /// Compute D = A × B + C with packed BF16 inputs and F32 accumulators.
    /// All sources precede writes, so C may overlap the four distinct D
    /// registers in any order. Returns definitions in D order.
    pub fn mma_sync_bf16_m16n8k16(&mut self, dst: [Reg<'k, RegF32>; 4], a: [Def<'k, Reg32>; 4], b: [Def<'k, Reg32>; 2], c: [Def<'k, RegF32>; 4]) -> Result<[Def<'k, RegF32>; 4]>;
    /// Order shared CTA accesses across the generic and asynchronous proxies.
    pub fn fence_proxy_async_shared_cta(&mut self) -> Result<()>;
    /// Increase per-thread register allocation for consumer warpgroups
    /// (`setmaxnreg.inc.sync.aligned.u32`). Requires `Sm90a` or `Sm120a`.
    pub fn setmaxnreg_inc(&mut self, regs: u32) -> Result<()>;
    /// Decrease per-thread register allocation for producer warpgroups
    /// (`setmaxnreg.dec.sync.aligned.u32`). Requires `Sm90a` or `Sm120a`.
    pub fn setmaxnreg_dec(&mut self, regs: u32) -> Result<()>;
    /// Encode a canonical 64-bit Hopper WGMMA shared-memory matrix descriptor
    /// from CTA shared address `smem_addr` and `swizzle` (`Linear`, `Xor32B`,
    /// `Xor64B`, `Xor128B`).
    pub fn gmma_smem_desc(&mut self, dst: Reg<'k, Reg64>, smem_addr: Def<'k, Reg32>, swizzle: SwizzleKind) -> Result<Def<'k, Reg64>>;
    /// Advance a 64-bit Hopper WGMMA descriptor start address by `byte_delta`
    /// bytes (must be a multiple of 16 bytes).
    pub fn gmma_desc_add_byte_offset(&mut self, dst: Reg<'k, Reg64>, desc: Def<'k, Reg64>, byte_delta: u32) -> Result<Def<'k, Reg64>>;
    /// Order prior register accesses before subsequent WGMMA accesses.
    pub fn wgmma_fence(&mut self) -> Result<()>;
    /// Commit prior uncommitted WGMMA operations, without waiting for completion.
    pub fn wgmma_commit_group(&mut self) -> Result<()>;
    /// Wait until at most `max_pending` (0 through 7) committed groups remain.
    /// Construction does not track outstanding operations or prove readiness.
    pub fn wgmma_wait_group(&mut self, max_pending: u32) -> Result<()>;
    /// Issue BF16 `m64nNk16` with shared descriptors for A and B.
    /// Returned definitions name issued results in D order, not completion.
    /// Construction does not check descriptor contents or warpgroup participation.
    pub fn wgmma_mma_async_ss_bf16<const D: usize>(&mut self, acc: WgmmaAcc<'k, D>, desc_a: Def<'k, Reg64>, desc_b: Def<'k, Reg64>, trans_a: bool, trans_b: bool) -> Result<[Def<'k, RegF32>; D]>;
    /// Issue BF16 `m64nNk16` with four packed A words and a shared B descriptor.
    /// Only B can be transposed. Returned definitions name issued results in D
    /// order; they do not establish that A or D is ready for other accesses.
    pub fn wgmma_mma_async_rs_bf16<const D: usize>(&mut self, acc: WgmmaAcc<'k, D>, a: [Def<'k, Reg32>; 4], desc_b: Def<'k, Reg64>, trans_b: bool) -> Result<[Def<'k, RegF32>; D]>;
    /// Shuffle F32 bits from lane `lane_id ^ offset` with all 32 lanes named.
    /// The offset must be in `0..32`. Construction does not check participation.
    pub fn shfl_bfly_f32(&mut self, dst: Reg<'k, RegF32>, src: Def<'k, RegF32>, offset: u32) -> Result<Def<'k, RegF32>>;
    /// Compute `max.f32` from two live registers. Either may also be `dst`.
    pub fn max_f32(&mut self, dst: Reg<'k, RegF32>, lhs: Def<'k, RegF32>, rhs: Def<'k, RegF32>) -> Result<Def<'k, RegF32>>;
    /// Approximate the base-two exponential with `ex2.approx.ftz.f32`.
    pub fn ex2_approx_ftz_f32(&mut self, dst: Reg<'k, RegF32>, src: Def<'k, RegF32>) -> Result<Def<'k, RegF32>>;
    /// Approximate the reciprocal with `rcp.approx.ftz.f32`.
    pub fn rcp_approx_ftz_f32(&mut self, dst: Reg<'k, RegF32>, src: Def<'k, RegF32>) -> Result<Def<'k, RegF32>>;
    /// Fused multiply-add rounded to nearest-even (`fma.rn.f32`).
    pub fn fma_rn_f32(&mut self, dst: Reg<'k, RegF32>, a: Def<'k, RegF32>, b: Def<'k, RegF32>, c: Def<'k, RegF32>) -> Result<Def<'k, RegF32>>;
    /// Floating-point addition rounded to nearest-even (`add.rn.f32`).
    pub fn add_rn_f32(&mut self, dst: Reg<'k, RegF32>, a: Def<'k, RegF32>, b: impl Into<Source<'k, RegF32>>) -> Result<Def<'k, RegF32>>;
    /// Floating-point subtraction rounded to nearest-even (`sub.rn.f32`).
    pub fn sub_rn_f32(&mut self, dst: Reg<'k, RegF32>, a: Def<'k, RegF32>, b: Def<'k, RegF32>) -> Result<Def<'k, RegF32>>;
    /// Floating-point multiplication rounded to nearest-even (`mul.rn.f32`).
    pub fn mul_rn_f32(&mut self, dst: Reg<'k, RegF32>, a: Def<'k, RegF32>, b: impl Into<Source<'k, RegF32>>) -> Result<Def<'k, RegF32>>;
}

/// One static definition. Superseded definitions remain valid observations,
/// but cannot stand for operands read after the register was overwritten.
// traits: Clone, Copy, Debug, Send, Sync
pub struct Def<'k, T> { /* opaque */ }
impl<'k, T> Def<'k, T> {
    /// Underlying virtual register slot targeted by this definition.
    pub fn reg(self) -> Reg<'k, T>;
}

/// A reusable destination in one virtual register bank of one kernel.
// traits: Clone, Copy, Debug, Send, Sync
pub struct Reg<'k, T> { /* opaque */ }

/// Live U32 and F32 definitions, in the same order at entry, backedge and exit.
pub type LoopState<'k, const U: usize, const F: usize> = ([Def<'k, Reg32>; U], [Def<'k, RegF32>; F]);

/// A register value or an immediate word in the instruction's actual bank.
// traits: Clone, Copy, Send, Sync
pub enum Source<'k, T: SourceBank> {
    /// Live register definition in the matching bank.
    Def(Def<'k, T>),
    /// Raw 32-bit immediate word.
    Bits(u32),
    /// The F32 word is part of the executable instruction. Its exact source
    /// is checked during operand validation, not inferred from the word.
    Rounded {
        /// Exact symbolic constant rounded into `bits`.
        value: T::Constant,
        /// IEEE-754 F32 bit pattern emitted in the PTX instruction.
        bits: u32,
    },
}
impl<'k, T: SourceBank> From<Def<'k, T>> for Source<'k, T> {}
impl<T: SourceBank> From<u32> for Source<'_, T> {}

/// The payload of a rounded immediate is fixed by its instruction bank.
pub trait SourceBank {
    /// Compile-time rounded constant representation valid for this bank.
    type Constant: Copy;
}

/// Build one observation suggestion without inserting an instruction or allocating a register.
// traits: Send, Sync
pub struct Hint<'a, 'k> { /* opaque */ }
impl<'k> Hint<'_, 'k> {
    /// Suggest equality of a top-level ideal F32 result and one rank-1 frozen math element.
    pub fn represents(self, value: Reference<'k, Real, 1>, [index]: [u32; 1]);
    /// Suggest equality of a scoped F32 result (`TopLevel`, `LoopHeader`, or `LoopBody`)
    /// and a frozen math value at concrete rank-1 coordinate `index`.
    pub fn represents_point<const R: usize>(self, value: Reference<'k, Real, R>, index: u32);
    /// Suggest equality of a scoped F32 result (`TopLevel`, `LoopHeader`, or `LoopBody`)
    /// and a frozen math value at the active symbolic thread coordinate.
    pub fn represents_symbolic<const R: usize>(self, value: Reference<'k, Real, R>);
    /// Suggest equality of a scoped F32 loop-header or exit carry and the recurrence
    /// prefix `[0..iv)` of a frozen `Reduce`/`Fold` math value.
    pub fn represents_prefix<const R: usize>(self, value: Reference<'k, Real, R>, iv: Def<'k, Reg32>);
}

/// Static statement and scope handle captured during kernel authoring for
/// attaching advisory [`ReadsFrom`] and [`Track`] hints without mutating PTX.
// traits: Clone, Copy, Debug, Send, Sync
pub struct HintSite<'k> { /* opaque */ }
impl<'k> HintSite<'k> {
    /// Zero-based statement ordinal within this site's static scope.
    pub fn statement(self) -> u32;
    /// Static program scope (`TopLevel`, `LoopHeader`, or `LoopBody`) of this site.
    pub fn scope(self) -> HintScope;
}

/// Pure, read-only builder for a hint-local `Track` loop-header invariant DAG.
/// Emits zero PTX instructions and never mutates the physical kernel body.
// traits: Send, Sync
pub struct TrackBuilder<'k> { /* opaque */ }
impl<'k> TrackBuilder<'k> {
    /// Bind an F32 register definition with `projection` (`Ideal`, `Decoded`, or `Bits`).
    pub fn reg(&mut self, def: Def<'k, RegF32>, projection: Projection) -> TrackExpr<'k>;
    /// Bind an approved value from the frozen operator math graph at the active coordinate.
    pub fn spec_value<const R: usize>(&mut self, value: Reference<'k, Real, R>) -> TrackExpr<'k>;
    /// Constant boolean literal node in the hint-local DAG.
    pub fn bool_lit(&mut self, value: bool) -> TrackExpr<'k>;
    /// Constant mathematical integer literal node in the hint-local DAG.
    pub fn int(&mut self, value: i64) -> TrackExpr<'k>;
    /// Constant exact dyadic real `mantissa * 2^exponent` in the hint-local DAG.
    pub fn dyadic(&mut self, mantissa: i128, exponent: i64) -> TrackExpr<'k>;
    /// Arithmetic negation (`-arg`).
    pub fn neg(&mut self, arg: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Arithmetic sum (`lhs + rhs`).
    pub fn add(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Arithmetic difference (`lhs - rhs`).
    pub fn sub(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Arithmetic product (`lhs * rhs`).
    pub fn mul(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Exact real quotient (`lhs / rhs`).
    pub fn div(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Equality predicate (`lhs == rhs`).
    pub fn eq(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Strict less-than predicate (`lhs < rhs`).
    pub fn lt(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Less-than-or-equal predicate (`lhs <= rhs`).
    pub fn le(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Strict greater-than predicate (`lhs > rhs`).
    pub fn gt(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Greater-than-or-equal predicate (`lhs >= rhs`).
    pub fn ge(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k>;
    /// Conditional selection (`if cond { then_expr } else { else_expr }`).
    pub fn select(&mut self, cond: TrackExpr<'k>, then_expr: TrackExpr<'k>, else_expr: TrackExpr<'k>) -> TrackExpr<'k>;
}

/// Lifetime-branded expression handle inside a [`TrackBuilder`] loop-invariant DAG.
// traits: Clone, Copy, Debug, Send, Sync
pub struct TrackExpr<'k> { /* opaque */ }
impl<'k> TrackExpr<'k> {
    /// Topological node identifier within the hint-local `Track` DAG.
    pub fn id(self) -> ValueId;
}

/// Ordered F32 destinations for `m64nNk16`, with `D = N / 2` slots per lane.
/// `D` must be a multiple of four in `4..=128`. Each register occurs once.
// traits: Clone, Copy, Debug, Send, Sync
pub enum WgmmaAcc<'k, const D: usize> {
    /// `scale-d = 0`: write the product without reading D.
    New([Reg<'k, RegF32>; D]),
    /// `scale-d = 1`: add the product to these current definitions in place.
    InPlace([Def<'k, RegF32>; D]),
}

// ============================================================================
// 3. Shared Memory, Barriers & TMA Transfers
// ============================================================================

/// A static, 16-byte-aligned `.shared .b8` array in one kernel opening.
// traits: Clone, Copy, Debug, Send, Sync
pub struct SharedB8<'k> { /* opaque */ }

/// Monotonic bump allocator over one lifetime-branded `.extern .shared` arena.
// traits: Debug, Send, Sync
pub struct SharedArena<'k> { /* opaque */ }
impl<'k> SharedArena<'k> {
    /// Underlying `.extern .shared` region handle.
    pub fn region(&self) -> SharedB8<'k>;
    /// Total dynamic arena capacity in bytes.
    pub fn capacity(&self) -> u32;
    /// Number of bytes allocated so far from the arena.
    pub fn used(&self) -> u32;
    /// Base alignment of the arena in bytes.
    pub fn align(&self) -> u32;
    /// Reserve a disjoint aligned slice inside the dynamic shared arena.
    pub fn alloc(&mut self, bytes: u32, align_bytes: u32) -> Result<SharedSlice<'k>>;
}

/// An aligned byte range inside one lifetime-branded `.extern .shared` arena.
// traits: Clone, Copy, Debug, Send, Sync
pub struct SharedSlice<'k> { /* opaque */ }
impl<'k> SharedSlice<'k> {
    /// Backing `.extern .shared` region owning this slice.
    pub fn region(self) -> SharedB8<'k>;
    /// Byte offset of this slice from the start of its backing arena.
    pub fn offset(self) -> u32;
    /// Size of this slice in bytes.
    pub fn bytes(self) -> u32;
    /// Materialize the CTA shared address of this slice in `dst`.
    pub fn addr(self, k: &mut Kernel<'k>, dst: Reg<'k, Reg32>) -> Result<Def<'k, Reg32>>;
}

/// The base of a static shared region or a computed shared address.
// traits: Clone, Copy, Debug, Send, Sync
pub enum Mbarrier<'k> {
    /// Base address of a declared static shared-memory region.
    Static(SharedB8<'k>),
    /// Computed 32-bit CTA shared-memory address register.
    Indirect(Def<'k, Reg32>),
}
impl<'k> From<Def<'k, Reg32>> for Mbarrier<'k> {}
impl<'k> From<SharedB8<'k>> for Mbarrier<'k> {}

/// Multi-slot (`stages >= 2`) producer/consumer `mbarrier` ring with paired
/// `full` and `empty` 8-byte shared arrays and phase parity alternation.
// traits: Clone, Copy, Debug, Send, Sync
pub struct MbarrierRing<'k> { /* opaque */ }
impl<'k> MbarrierRing<'k> {
    /// Declare paired `full` and `empty` static `.shared` barrier arrays at
    /// kernel scope for `stages >= 2` pipeline slots.
    pub fn declare(k: &mut Kernel<'k>, stages: u32) -> Result<Self>;
    /// Number of pipeline stages in this barrier ring.
    pub fn stages(self) -> u32;
    /// Static shared array backing the `full` stage barriers.
    pub fn full_region(self) -> SharedB8<'k>;
    /// Static shared array backing the `empty` stage barriers.
    pub fn empty_region(self) -> SharedB8<'k>;
    /// Initialize every `full[s]` with `full_arrivals` and `empty[s]` with
    /// `empty_arrivals`, followed by `fence.mbarrier_init.release.cluster`.
    /// Call on an elected leader thread before a CTA `bar_sync`.
    pub fn init(self, k: &mut Kernel<'k>, full_arrivals: u32, empty_arrivals: u32) -> Result<()>;
    /// Compute `(full[slot], empty[slot])` shared addresses from materialized bases.
    pub fn slot_barriers(self, k: &mut Kernel<'k>, full_base: Def<'k, Reg32>, empty_base: Def<'k, Reg32>, slot: Def<'k, Reg32>) -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)>;
    /// Advance `(slot, parity)` in place: increment `slot`, wrapping to `0` and
    /// toggling `parity ^= 1` when `slot + 1 == stages`.
    pub fn advance_slot(self, k: &mut Kernel<'k>, slot: Def<'k, Reg32>, parity: Def<'k, Reg32>) -> Result<(Def<'k, Reg32>, Def<'k, Reg32>)>;
    /// Author a counted producer loop over `[iv, limit)` with increment `step`.
    /// Starts with `(slot = 0, parity = 1)`, waits on `empty[slot]` with the
    /// current parity before invoking `body(k, iv, slot, full[slot], floats)`,
    /// and advances `(slot, parity)` on each backedge.
    pub fn producer_loop<const F: usize>(self, k: &mut Kernel<'k>, iv: Def<'k, Reg32>, limit: Def<'k, Reg32>, step: u32, floats: [Def<'k, RegF32>; F], body: impl FnOnce(&mut Kernel<'k>, Def<'k, Reg32>, Def<'k, Reg32>, Def<'k, Reg32>, [Def<'k, RegF32>; F]) -> Result<[Def<'k, RegF32>; F]>) -> Result<(Def<'k, Reg32>, [Def<'k, RegF32>; F])>;
    /// Author a counted consumer loop over `[iv, limit)` with increment `step`.
    /// Starts with `(slot = 0, parity = 0)`, waits on `full[slot]` with the
    /// current parity before invoking `body(k, iv, slot, empty[slot], floats)`,
    /// and advances `(slot, parity)` on each backedge. The callback chooses
    /// when to signal `k.mbarrier_arrive(empty_slot)` after its final read.
    pub fn consumer_loop<const F: usize>(self, k: &mut Kernel<'k>, iv: Def<'k, Reg32>, limit: Def<'k, Reg32>, step: u32, floats: [Def<'k, RegF32>; F], body: impl FnOnce(&mut Kernel<'k>, Def<'k, Reg32>, Def<'k, Reg32>, Def<'k, Reg32>, [Def<'k, RegF32>; F]) -> Result<[Def<'k, RegF32>; F]>) -> Result<(Def<'k, Reg32>, [Def<'k, RegF32>; F])>;
}

/// A by-value tensor-map parameter, distinct from its backing buffer pointer.
// traits: Clone, Copy, Debug, Send, Sync
pub struct TensorMap<'k, const R: usize> { /* opaque */ }

/// The specific definition produced by `cvta.param.u64`, with its map identity.
/// An ordinary pointer or a different coordinate arity cannot stand in for it.
// traits: Clone, Copy, Debug, Send, Sync
pub struct TensorDescriptor<'k, const R: usize> { /* opaque */ }

// ============================================================================
// 4. Re-exported Target, Register & Frame Types
// ============================================================================

pub use verikernel_model::launch::TargetArch;

pub use verikernel_model::launch::DimExpr;

pub use verikernel_model::launch::CmpOp;

pub use verikernel_model::launch::SwizzleKind;

pub use verikernel_model::ir::SpecialReg;

pub use verikernel_model::ir::Constant;

pub use verikernel_model::ir::Pred;

pub use verikernel_model::ir::Reg32;

pub use verikernel_model::ir::Reg64;

pub use verikernel_model::ir::RegF32;

pub use verikernel_format::hint::Hints;

pub use verikernel_format::hint::Represents;

pub use verikernel_format::hint::HintScope;

pub use verikernel_format::hint::TargetSlice;

pub use verikernel_format::hint::ScopedRepresents;

pub use verikernel_format::hint::ReadsFrom;

pub use verikernel_format::hint::Projection;

pub use verikernel_format::hint::TrackBinding;

pub use verikernel_format::hint::Track;

pub use verikernel_format::hint::OwnedTrack;

pub use verikernel_format::hint::OwnedHints;

pub use verikernel_format::WireError;

pub use verikernel_format::EmitError;
