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
    Def, Hint, Kernel, LoopState, Mbarrier, Reg, SharedB8, Source, SourceBank, TensorDescriptor,
    TensorMap, WgmmaAcc,
};
pub use verikernel_format::hint::{Hints, Represents};
use verikernel_format::{WireError, freeze_launch, freeze_program, freeze_spec};
pub use verikernel_model::ir::{Constant, Pred, Reg32, Reg64, RegF32, SpecialReg};
pub use verikernel_model::launch::{CmpOp, SwizzleKind, TargetArch};
use verikernel_model::launch::{CoreLaunch, CoreParamDecl, CoreParamKind, DimExpr};
use verimath::{Frozen, OpSpec, Storage, definition::Function};

/// Construction errors are local to the author. They are not counterexamples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Capacity,
    OutOfScope,
    ZeroStep,
    InvalidShuffleOffset(u32),
    UnsupportedWgmmaTarget(TargetArch),
    InvalidWgmmaSlots(usize),
    InvalidWgmmaPending(u32),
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

    fn bind(self, s: &OpSpec) -> Result<CoreLaunch> {
        if !s.domain.scalars.is_empty() {
            return Err(Error::ScalarParameters);
        }
        let mut params = Vec::with_capacity(s.domain.buffers.len());
        for i in 0..s.domain.buffers.len() {
            let param_id = u32::try_from(i).map_err(|_| Error::Capacity)?;
            params.push(parameter(
                self.entry.as_bytes(),
                param_id,
                CoreParamKind::Ptr { buf_id: param_id },
            ));
        }
        Ok(CoreLaunch {
            entry_name: self.entry.as_bytes().to_vec(),
            target_arch: self.target,
            grid: self.grid.map(|val| DimExpr::Const { val }),
            block: self.block,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params,
            tensor_maps: vec![],
            shared_regions: vec![],
        })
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
pub fn build<F: Function>(
    op: &Frozen<F>,
    launch: Launch<'_>,
    author: impl for<'k> FnOnce(&mut Kernel<'k>, F::Op<'k>) -> Result<()>,
) -> Result<Submission> {
    let bound = launch.bind(op.data())?;
    let (program, bound, observations) = op
        .with(|ports| {
            let mut k = Kernel::new(bound);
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
