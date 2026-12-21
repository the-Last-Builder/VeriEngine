//! Author typed PTX against the positions of a frozen Rust function.
//! Construction is not verification. Only the three complete frames enter
//! the authoritative problem; suggestions are optional and untrusted.
//!
//! ```
//! use verimath::{function, Contract, Real, Tensor, Value};
//! use verikernel::{build, Launch, TargetArch};
//!
//! #[function(outputs(y))]
//! fn copy(x: Value<Real, 1>) -> Value<Real, 1> { x }
//!
//! # fn main() -> verikernel::Result<()> {
//! let t = Tensor::f32([1]);
//! let op = copy::freeze(copy::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
//! let candidate = build(&op, Launch::scalar("copy_word", TargetArch::Sm90a), |k, op| {
//!     let (src, dst) = (k.rd()?, k.rd()?);
//!     let src = k.ld_param_u64(src, op.ports().x)?;
//!     let dst = k.ld_param_u64(dst, op.ports().y)?;
//!     let reg = k.f32()?;
//!     let word = k.ld_global_f32(reg, src)?;
//!     k.hint(word).represents(op.math().y, [0]);
//!     k.st_global_f32(dst, word)
//! })?;
//! assert_eq!(candidate.hints().observations.len(), 1);
//! # Ok(()) }
//! ```
//!
//! A register or definition from another opening cannot become an operand.
//!
//! ```compile_fail
//! use verikernel::Kernel;
//! fn mix<'a, 'b>(a: &mut Kernel<'a>, b: &mut Kernel<'b>) -> verikernel::Result<()> {
//!     let r = a.f32()?;
//!     b.mov_f32(r, 0)?;
//!     Ok(())
//! }
//! # fn main() {}
//! ```
//!
//! An approved port from a different opening cannot become a parameter.
//!
//! ```compile_fail
//! use verikernel::Kernel;
//! use verimath::{Input, Port, Real};
//! fn rebind<'a, 'b>(k: &mut Kernel<'a>, foreign: Port<'b, Input, Real, 1>) -> verikernel::Result<()> {
//!     let p = k.rd()?;
//!     k.ld_param_u64(p, foreign)?;
//!     Ok(())
//! }
//! # fn main() {}
//! ```
//!
//! The instruction bank is part of an operand's type.
//!
//! ```compile_fail,E0308
//! use verikernel::Kernel;
//! fn wrong_bank(k: &mut Kernel<'_>) -> verikernel::Result<()> {
//!     let r = k.r()?;
//!     k.mov_f32(r, 0)?;
//!     Ok(())
//! }
//! # fn main() {}
//! ```
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod instructions;

pub use instructions::{
    Def, Hint, HintSite, Kernel, LoopState, Mbarrier, MbarrierRing, Reg, SharedArena, SharedB8,
    SharedSlice, Source, SourceBank, TensorDescriptor, TensorMap, TrackBuilder, TrackExpr,
    WgmmaAcc,
};
pub use verikernel_format::hint::{
    HintScope, Hints, OwnedHints, OwnedTrack, Projection, ReadsFrom, Represents, ScopedRepresents,
    TargetSlice, Track, TrackBinding,
};
pub use verikernel_format::{EmitError, WireError};
use verikernel_format::{
    encode_ptx, freeze_hints, freeze_launch, freeze_program, freeze_spec, read_launch, read_program,
};
pub use verikernel_model::ir::{Constant, Pred, Reg32, Reg64, RegF32, SpecialReg};
pub use verikernel_model::launch::{CmpOp, DimExpr, SwizzleKind, TargetArch};
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind};
use verimath::{Frozen, OpSpec, Storage, definition::Function};

/// Construction errors are local to the author. They are not counterexamples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    Projection(verimath::Error),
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
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn arch_max_smem_bytes(target: TargetArch) -> u32 {
    match target {
        TargetArch::Sm90 | TargetArch::Sm90a => 232_448,
        TargetArch::Sm120 | TargetArch::Sm120a => 101_376,
    }
}

/// The entry name is an external symbol, never a buffer or formula lookup key.
#[derive(Clone, Copy, Debug)]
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
    pub fn scalar(entry: &'a str, target: TargetArch) -> Self {
        Self {
            entry,
            target,
            grid: [1; 3],
            block: [1; 3],
        }
    }

    /// Promote to a [`LaunchConfig`] with symbolic grid expressions.
    pub fn with_symbolic_grid(self, grid: [DimExpr; 3]) -> LaunchConfig<'a> {
        LaunchConfig::from(self).with_grid(grid)
    }

    /// Promote to a [`LaunchConfig`] with a dynamic shared-memory reservation.
    pub fn with_dynamic_smem(self, bytes: u32) -> LaunchConfig<'a> {
        LaunchConfig::from(self).with_dynamic_smem(bytes)
    }

    /// Promote to a [`LaunchConfig`] with an explicit `.maxnreg` bound.
    pub fn with_maxnreg(self, regs: u32) -> LaunchConfig<'a> {
        LaunchConfig::from(self).with_maxnreg(regs)
    }
}

/// Full launch configuration supporting symbolic `DimExpr` grid extents,
/// dynamic shared-memory reservations (`> 48 KiB`), and `.maxnreg` bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub fn new(entry: &'a str, target: TargetArch, grid: [DimExpr; 3], block: [u32; 3]) -> Self {
        Self {
            entry,
            target,
            grid,
            block,
            dynamic_smem_bytes: 0,
            maxnreg: None,
        }
    }

    /// Replace the 3D grid expressions.
    pub fn with_grid(mut self, grid: [DimExpr; 3]) -> Self {
        self.grid = grid;
        self
    }

    /// Set the dynamic shared-memory reservation in bytes.
    pub fn with_dynamic_smem(mut self, bytes: u32) -> Self {
        self.dynamic_smem_bytes = bytes;
        self
    }

    /// Set the `.maxnreg` per-thread register cap.
    pub fn with_maxnreg(mut self, regs: u32) -> Self {
        self.maxnreg = Some(regs);
        self
    }

    fn validate(&self) -> Result<()> {
        for expr in self.grid {
            if matches!(
                expr,
                DimExpr::DivConst { divisor: 0, .. } | DimExpr::CdivConst { divisor: 0, .. }
            ) {
                return Err(Error::InvalidGridExpr);
            }
        }
        if let Some(limit) = self.maxnreg
            && (!(24..=255).contains(&limit) || !limit.is_multiple_of(8))
        {
            return Err(Error::InvalidMaxNReg(limit));
        }
        if self.dynamic_smem_bytes > arch_max_smem_bytes(self.target) {
            return Err(Error::Capacity);
        }
        Ok(())
    }

    fn unbound(self) -> Result<CoreLaunch> {
        self.validate()?;
        Ok(CoreLaunch {
            entry_name: self.entry.as_bytes().to_vec(),
            target_arch: self.target,
            grid: self.grid,
            block: self.block,
            static_smem_bytes: 0,
            dynamic_smem_bytes: self.dynamic_smem_bytes,
            max_smem_limit: self.dynamic_smem_bytes,
            maxnreg: self.maxnreg,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![],
        })
    }

    fn bind(self, s: &OpSpec) -> Result<(CoreLaunch, u32)> {
        self.validate()?;
        let buf_count = u32::try_from(s.domain.buffers.len()).map_err(|_| Error::Capacity)?;
        let total_params = s
            .domain
            .buffers
            .len()
            .checked_add(s.domain.scalars.len())
            .ok_or(Error::Capacity)?;
        let mut params = Vec::with_capacity(total_params);
        for i in 0..s.domain.buffers.len() {
            let param_id = u32::try_from(i).map_err(|_| Error::Capacity)?;
            params.push(parameter(
                self.entry.as_bytes(),
                param_id,
                CoreParamKind::Ptr { buf_id: param_id },
            ));
        }
        for (j, scalar) in s.domain.scalars.iter().enumerate() {
            if scalar.dtype != Storage::U32 {
                return Err(Error::ScalarParameters);
            }
            let scalar_id = u32::try_from(j).map_err(|_| Error::Capacity)?;
            let param_id = buf_count.checked_add(scalar_id).ok_or(Error::Capacity)?;
            let dim_id = match scalar.binds_dim {
                Some(id) => id,
                None if s.domain.dims.is_empty() => scalar_id,
                None => return Err(Error::ScalarParameters),
            };
            params.push(parameter(
                self.entry.as_bytes(),
                param_id,
                CoreParamKind::ScalarDim { dim_id },
            ));
        }
        Ok((
            CoreLaunch {
                entry_name: self.entry.as_bytes().to_vec(),
                target_arch: self.target,
                grid: self.grid,
                block: self.block,
                static_smem_bytes: 0,
                dynamic_smem_bytes: self.dynamic_smem_bytes,
                max_smem_limit: self.dynamic_smem_bytes,
                maxnreg: self.maxnreg,
                params,
                tensor_maps: vec![],
                shared_regions: vec![],
            },
            buf_count,
        ))
    }
}

impl<'a> From<Launch<'a>> for LaunchConfig<'a> {
    fn from(launch: Launch<'a>) -> Self {
        Self {
            entry: launch.entry,
            target: launch.target,
            grid: launch.grid.map(|val| DimExpr::Const { val }),
            block: launch.block,
            dynamic_smem_bytes: 0,
            maxnreg: None,
        }
    }
}

fn parameter(entry: &[u8], param_id: u32, kind: CoreParamKind) -> CoreParamDecl {
    let mut name = format!("arg_{param_id}");
    if name.as_bytes() == entry {
        name.push('_');
    }
    CoreParamDecl {
        param_id,
        name: name.into_bytes(),
        kind,
    }
}

pub(crate) fn is_valid_ptx_symbol(name: &[u8]) -> bool {
    if name.is_empty() {
        return false;
    }
    let first = name[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    if !name[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$')
    {
        return false;
    }
    if name.len() >= 3
        && name[0] == b'L'
        && name[1] == b'_'
        && (name == b"L_DONE" || name[2..].iter().all(u8::is_ascii_digit))
    {
        return false;
    }
    true
}

/// An immutable submission. No process identity or handle escapes the builder.
pub struct Submission {
    contract: Vec<u8>,
    program: Vec<u8>,
    launch: Vec<u8>,
    observations: Vec<Represents>,
    scoped: Vec<ScopedRepresents>,
    reads_from: Vec<ReadsFrom>,
    tracks: Vec<OwnedTrack>,
}

impl Submission {
    /// S, P and L respectively. Approve S independently of the kernel author.
    pub fn frames(&self) -> (&[u8], &[u8], &[u8]) {
        (&self.contract, &self.program, &self.launch)
    }

    /// Borrow untrusted advisory observations, scoped observations, and `ReadsFrom`
    /// hints attached during authoring. Use [`Submission::with_hints`] or
    /// [`Submission::hints_bytes`] to also include attached `Track` invariant DAGs.
    pub fn hints(&self) -> Hints<'_> {
        Hints {
            contract: &self.contract,
            program: &self.program,
            launch: &self.launch,
            observations: &self.observations,
            scoped: &self.scoped,
            reads_from: &self.reads_from,
            tracks: &[],
        }
    }

    /// Borrow the complete 3-primitive [`Hints`] envelope (including all attached
    /// [`Track`] invariant DAGs) for the duration of `use_hints`.
    pub fn with_hints<R>(&self, use_hints: impl FnOnce(&Hints<'_>) -> R) -> R {
        let track_slices: Vec<Track<'_>> = self.tracks.iter().map(OwnedTrack::as_track).collect();
        let hints = Hints {
            contract: &self.contract,
            program: &self.program,
            launch: &self.launch,
            observations: &self.observations,
            scoped: &self.scoped,
            reads_from: &self.reads_from,
            tracks: &track_slices,
        };
        use_hints(&hints)
    }

    /// Clone all attached 3-primitive advisory hints into an owned [`OwnedHints`] value.
    pub fn owned_hints(&self) -> OwnedHints {
        OwnedHints {
            contract: self.contract.clone(),
            program: self.program.clone(),
            launch: self.launch.clone(),
            observations: self.observations.clone(),
            scoped: self.scoped.clone(),
            reads_from: self.reads_from.clone(),
            tracks: self
                .tracks
                .iter()
                .map(|t| OwnedTrack {
                    loop_statement: t.loop_statement,
                    bindings: t.bindings.clone(),
                    nodes: t.nodes.clone(),
                    root: t.root,
                })
                .collect(),
        }
    }

    /// Freeze all attached 3-primitive advisory hints into canonical `'H'` v1 wire bytes
    /// suitable for passing to `verikernel verify --hints` or `verikernel package --hints`.
    pub fn hints_bytes(&self) -> Result<Vec<u8>> {
        self.with_hints(freeze_hints).map_err(Error::Hints)
    }

    /// Lower and encode the submission's canonical PTX preview bytes.
    /// Preview bytes are unverified and must not bypass formal verification.
    pub fn ptx_bytes(&self) -> Result<Vec<u8>> {
        let launch = read_launch(&self.launch).map_err(Error::Launch)?;
        let program = read_program(&self.program).map_err(Error::Program)?;
        encode_ptx(&launch, &program).map_err(Error::Emit)
    }
}

/// Unverified canonical PTX preview emitted from a standalone kernel opening.
/// Preview bytes carry no verification proof and cannot bypass formal checking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxPreview {
    ptx: String,
    static_smem_bytes: u32,
    dynamic_smem_bytes: u32,
}

impl PtxPreview {
    /// Canonical PTX bytes emitted by the verified structural encoder.
    pub fn ptx_bytes(&self) -> &[u8] {
        self.ptx.as_bytes()
    }

    /// Canonical PTX text emitted by the verified structural encoder.
    pub fn ptx_text(&self) -> &str {
        &self.ptx
    }

    /// Total static `.shared` footprint in bytes, including inter-array padding.
    pub fn static_smem_bytes(&self) -> u32 {
        self.static_smem_bytes
    }

    /// Dynamic `.extern .shared` reservation in bytes.
    pub fn dynamic_smem_bytes(&self) -> u32 {
        self.dynamic_smem_bytes
    }
}

/// Open a fresh physical owner together with the approved interface. Freezing
/// never runs the math body again or translates through textual PTX.
pub fn build<'a, F: Function>(
    op: &Frozen<F>,
    launch: impl Into<LaunchConfig<'a>>,
    author: impl for<'k> FnOnce(&mut Kernel<'k>, F::Op<'k>) -> Result<()>,
) -> Result<Submission> {
    let (bound, scalar_param_base) = launch.into().bind(op.data())?;
    let (program, bound, hints) = op
        .with(|ports| {
            let mut k = Kernel::new(bound, scalar_param_base, true);
            author(&mut k, ports)?;
            k.finish()
        })
        .map_err(Error::Projection)??;
    Ok(Submission {
        contract: freeze_spec(op.data()).map_err(Error::Contract)?,
        program: freeze_program(&program).map_err(Error::Program)?,
        launch: freeze_launch(&bound).map_err(Error::Launch)?,
        observations: hints.observations,
        scoped: hints.scoped,
        reads_from: hints.reads_from,
        tracks: hints.tracks,
    })
}

/// Author a standalone typed PTX kernel without a frozen operator contract,
/// lowering directly to canonical PTX preview bytes for simulation or assembly.
pub fn build_unverified<'a>(
    launch: impl Into<LaunchConfig<'a>>,
    author: impl for<'k> FnOnce(&mut Kernel<'k>) -> Result<()>,
) -> Result<PtxPreview> {
    let bound = launch.into().unbound()?;
    let mut k = Kernel::new(bound, 0, false);
    author(&mut k)?;
    let (program, bound, _) = k.finish()?;
    let bytes = encode_ptx(&bound, &program).map_err(Error::Emit)?;
    let ptx = String::from_utf8(bytes).map_err(|_| Error::Emit(EmitError::InvalidSymbolName))?;
    Ok(PtxPreview {
        ptx,
        static_smem_bytes: bound.static_smem_bytes,
        dynamic_smem_bytes: bound.dynamic_smem_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_format::read_spec;
    use verimath::{Contract, Int, Real, Tensor, Value, function};

    #[function(outputs(y))]
    fn with_scalar(x: Value<Real, 1>, _n: Value<Int, 0>) -> Value<Real, 1> {
        x
    }

    #[test]
    fn bind_rejects_unbound_u32_scalar_when_symbolic_dims_exist() {
        let v = Tensor::f32([16]);
        let op = with_scalar::freeze(
            with_scalar::Tensors {
                x: v,
                _n: Tensor::<Int, 0>::new(Storage::U32, []),
                y: v,
            },
            Contract::exact_bits(),
        )
        .unwrap();
        let cfg = LaunchConfig::from(Launch::scalar("k", TargetArch::Sm120a));

        // Concrete domain (`dims` empty) permits `binds_dim: None` and assigns `dim_id = 0`.
        let (bound_concrete, base) = cfg.bind(op.data()).unwrap();
        assert_eq!(base, 2);
        assert_eq!(
            bound_concrete.params[2].kind,
            CoreParamKind::ScalarDim { dim_id: 0 }
        );

        // Inject one symbolic dimension (`min=1, max=128, multiple_of=1`) into the frozen spec
        // while keeping the scalar unbound (`binds_dim: None`).
        let raw = freeze_spec(op.data()).unwrap();
        assert_eq!(&raw[..6], &[b'S', 1, 0, 0, 0, 0]);
        let mut patched = Vec::with_capacity(raw.len() + 24);
        patched.extend_from_slice(&[b'S', 1]);
        patched.extend_from_slice(&1u32.to_le_bytes());
        patched.extend_from_slice(&1u64.to_le_bytes());
        patched.extend_from_slice(&128u64.to_le_bytes());
        patched.extend_from_slice(&1u64.to_le_bytes());
        patched.extend_from_slice(&raw[6..]);
        let mut sym_spec = read_spec(&patched).unwrap();
        assert_eq!(sym_spec.domain.dims.len(), 1);
        assert_eq!(sym_spec.domain.scalars[0].binds_dim, None);

        assert_eq!(cfg.bind(&sym_spec).err(), Some(Error::ScalarParameters));
        sym_spec.domain.scalars[0].binds_dim = Some(0);
        let (bound_sym, _) = cfg.bind(&sym_spec).unwrap();
        assert_eq!(
            bound_sym.params[2].kind,
            CoreParamKind::ScalarDim { dim_id: 0 }
        );
    }
}
