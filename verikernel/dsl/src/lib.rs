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
    Def, Hint, Kernel, LoopState, Mbarrier, MbarrierRing, Reg, SharedArena, SharedB8, SharedSlice,
    Source, SourceBank, TensorDescriptor, TensorMap, WgmmaAcc,
};
pub use verikernel_format::hint::{Hints, Represents};
use verikernel_format::{WireError, freeze_launch, freeze_program, freeze_spec};
pub use verikernel_model::ir::{Constant, Pred, Reg32, Reg64, RegF32, SpecialReg};
pub use verikernel_model::launch::{CmpOp, DimExpr, SwizzleKind, TargetArch};
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind};
use verimath::{Frozen, OpSpec, Storage, definition::Function};

/// Construction errors are local to the author. They are not counterexamples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Capacity,
    OutOfScope,
    ZeroStep,
    InvalidShuffleOffset(u32),
    UnsupportedWgmmaTarget(TargetArch),
    UnsupportedSetMaxNRegTarget(TargetArch),
    InvalidWgmmaSlots(usize),
    InvalidWgmmaPending(u32),
    InvalidMaxNReg(u32),
    InvalidGridExpr,
    InvalidSharedAlignment(u32),
    DuplicateExternShared,
    InvalidRingStages(u32),
    UnsupportedWgmmaSwizzle(SwizzleKind),
    UnalignedDescriptorOffset(u32),
    InvalidSwizzleStride(u32),
    DuplicateDestination,
    NestedSharedDeclaration,
    NestedTensorMapDeclaration,
    InvalidTensorMapShape,
    ShortBarrierRegion,
    InvalidArrivalCount(u32),
    InvalidTransactionSize(u32),
    InvalidParity(u32),
    InvalidBulkPending(u32),
    EmptySharedRegion,
    InvalidLoopState,
    LoopInvariant,
    NestedObservation,
    ScalarParameters,
    UnsupportedPointerStorage(Storage),
    Projection(verimath::Error),
    Superseded { definition: u32, replacement: u32 },
    Contract(WireError),
    Program(WireError),
    Launch(WireError),
}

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
    pub entry: &'a str,
    pub target: TargetArch,
    pub grid: [u64; 3],
    pub block: [u32; 3],
}

impl<'a> Launch<'a> {
    pub fn scalar(entry: &'a str, target: TargetArch) -> Self {
        Self {
            entry,
            target,
            grid: [1; 3],
            block: [1; 3],
        }
    }

    pub fn with_symbolic_grid(self, grid: [DimExpr; 3]) -> LaunchConfig<'a> {
        LaunchConfig::from(self).with_grid(grid)
    }

    pub fn with_dynamic_smem(self, bytes: u32) -> LaunchConfig<'a> {
        LaunchConfig::from(self).with_dynamic_smem(bytes)
    }

    pub fn with_maxnreg(self, regs: u32) -> LaunchConfig<'a> {
        LaunchConfig::from(self).with_maxnreg(regs)
    }
}

/// Full launch configuration supporting symbolic `DimExpr` grid extents,
/// dynamic shared-memory reservations (`> 48 KiB`), and `.maxnreg` bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchConfig<'a> {
    pub entry: &'a str,
    pub target: TargetArch,
    pub grid: [DimExpr; 3],
    pub block: [u32; 3],
    pub dynamic_smem_bytes: u32,
    pub maxnreg: Option<u32>,
}

impl<'a> LaunchConfig<'a> {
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

    pub fn with_grid(mut self, grid: [DimExpr; 3]) -> Self {
        self.grid = grid;
        self
    }

    pub fn with_dynamic_smem(mut self, bytes: u32) -> Self {
        self.dynamic_smem_bytes = bytes;
        self
    }

    pub fn with_maxnreg(mut self, regs: u32) -> Self {
        self.maxnreg = Some(regs);
        self
    }

    fn bind(self, s: &OpSpec) -> Result<(CoreLaunch, u32)> {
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

/// An immutable submission. No process identity or handle escapes the builder.
pub struct Submission {
    contract: Vec<u8>,
    program: Vec<u8>,
    launch: Vec<u8>,
    observations: Vec<Represents>,
}

impl Submission {
    /// S, P and L respectively. Approve S independently of the kernel author.
    pub fn frames(&self) -> (&[u8], &[u8], &[u8]) {
        (&self.contract, &self.program, &self.launch)
    }

    pub fn hints(&self) -> Hints<'_> {
        Hints {
            contract: &self.contract,
            program: &self.program,
            launch: &self.launch,
            observations: &self.observations,
        }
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
    let (program, bound, observations) = op
        .with(|ports| {
            let mut k = Kernel::new(bound, scalar_param_base);
            author(&mut k, ports)?;
            k.finish()
        })
        .map_err(Error::Projection)??;
    Ok(Submission {
        contract: freeze_spec(op.data()).map_err(Error::Contract)?,
        program: freeze_program(&program).map_err(Error::Program)?,
        launch: freeze_launch(&bound).map_err(Error::Launch)?,
        observations,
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
