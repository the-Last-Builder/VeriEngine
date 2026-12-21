//! Ordinary Rust builds the canonical operator graph once. The graph, not the
//! source or the generated interface, is the object a consumer must approve.
//!
//! ```
//! use verimath::{function, Contract, Real, Tensor, Value};
//!
//! #[function(outputs(sum, square))]
//! fn pair(x: Value<Real, 1>, y: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
//!     let sum = x + y;
//!     (sum, sum * sum)
//! }
//! # fn main() -> verimath::Result<()> {
//! let v = Tensor::f32([16]);
//! let op = pair::freeze(pair::Tensors { x: v, y: v, sum: v, square: v },
//!                       Contract::exact_bits())?;
//! op.with(|p| assert_eq!(p.math().square.id(), op.data().math.outputs[1].body))?;
//! # Ok(())
//! # }
//! ```
//!
//! Each opening has a fresh lifetime, even for two instances of the same definition.
//!
//! ```compile_fail,E0521
//! use verimath::{function, Contract, Real, Tensor, Value};
//! #[function(outputs(y))]
//! fn copy(x: Value<Real, 1>) -> Value<Real, 1> { x }
//! # fn main() {
//! let v = Tensor::f32([1]);
//! let make = || copy::freeze(copy::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
//! let (a, b) = (make(), make());
//! a.with(|a| b.with(|b| { let mut ports = *a.ports(); ports.x = b.ports().x; }).unwrap()).unwrap();
//! # }
//! ```
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::marker::PhantomData;

#[doc(hidden)]
pub mod definition;
pub mod graph;
mod value;

pub use graph::{CutBuilder, GraphBuilder, SlotId};
pub use value::{Bool, Domain, Int, Real, Value};
pub use verimath_macros::function;
pub use verimath_model::graph::{
    CallBinding, CallCut, CutInputSpec, CutOutputOverride, CutRegion, GraphSpec, SlotDecl,
    SlotKind, StateTransition,
};
pub use verimath_model::opspec::{
    BinaryOp, DimBound, Expr, Mode, OpSpec, ReduceKind, Storage, TolerancePolicy, ToleranceScale,
    UnaryOp, ValueId,
};
pub use verimath_model::{CoreDy, CoreValueRange};

/// A construction error, never a judgment about kernel correctness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Capacity,
    InvalidPosition {
        slot: usize,
    },
    InvalidElement {
        storage: Storage,
    },
    EmptyAxis {
        axis: usize,
    },
    InvalidAxis {
        axis: usize,
    },
    InvalidDim {
        dim_id: u32,
    },
    InvalidBufferSlot {
        slot: u32,
    },
    Shape {
        axis: usize,
        expected: u64,
        actual: u64,
    },
    SymbolicShape {
        axis: usize,
    },
    ScalarOutput,
    /// A recurrence-local value was used outside its binding or as a module output.
    InvalidBinding,
    InvalidUpdate,
    InvalidInputPolicy,
    InvalidProtection,
    OutputRange,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Symbolic runtime dimension bound (`min <= dim <= max`, divisible by `multiple_of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim {
    pub id: u32,
    pub min: u64,
    pub max: u64,
    pub multiple_of: u64,
}

impl Dim {
    /// Construct a symbolic dimension with explicit bounds and divisibility.
    pub const fn new(id: u32, min: u64, max: u64, multiple_of: u64) -> Self {
        Self {
            id,
            min,
            max,
            multiple_of,
        }
    }

    /// Construct a symbolic dimension with unit stride (`multiple_of = 1`).
    pub const fn bounded(id: u32, min: u64, max: u64) -> Self {
        Self::new(id, min, max, 1)
    }

    /// Convert to the canonical model `DimBound`.
    pub const fn bound(self) -> DimBound {
        DimBound {
            min: self.min,
            max: self.max,
            multiple_of: self.multiple_of,
        }
    }
}

/// One tensor axis extent: either a concrete positive length or a symbolic runtime [`Dim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Const(u64),
    Sym(Dim),
}

impl From<u64> for Axis {
    fn from(val: u64) -> Self {
        Self::Const(val)
    }
}

impl From<Dim> for Axis {
    fn from(dim: Dim) -> Self {
        Self::Sym(dim)
    }
}

const fn const_axes<const R: usize>(shape: [u64; R]) -> [Axis; R] {
    let mut out = [Axis::Const(0); R];
    let mut i = 0;
    while i < R {
        out[i] = Axis::Const(shape[i]);
        i += 1;
    }
    out
}

/// Static or symbolic storage declaration for an ideal `D` tensor.
/// Rank zero denotes a scalar input.
#[derive(Clone, Copy, Debug)]
pub struct Tensor<D, const R: usize> {
    storage: Storage,
    shape: [Axis; R],
    binds_dim: Option<Dim>,
    range: Option<CoreValueRange>,
    tolerance: Option<TolerancePolicy>,
    protected: bool,
    element: PhantomData<D>,
}

impl<D, const R: usize> Tensor<D, R> {
    /// Concrete static shape declaration. Element compatibility is checked on freeze.
    pub const fn new(storage: Storage, shape: [u64; R]) -> Self {
        Self::with_axes(storage, const_axes(shape))
    }

    /// Static or symbolic shape declaration using explicit [`Axis`] extents.
    pub const fn with_axes(storage: Storage, shape: [Axis; R]) -> Self {
        Self {
            storage,
            shape,
            binds_dim: None,
            range: None,
            tolerance: None,
            protected: false,
            element: PhantomData,
        }
    }

    /// Replace axis `axis` with a symbolic runtime [`Dim`] (panics at const time if `axis >= R`).
    pub const fn with_dim(mut self, axis: usize, dim: Dim) -> Self {
        self.shape[axis] = Axis::Sym(dim);
        self
    }

    /// Restrict the old value of a readable input or state.
    pub const fn range(mut self, range: CoreValueRange) -> Self {
        self.range = Some(range);
        self
    }

    /// Override the default only for this output or updated state.
    pub const fn tolerance(mut self, policy: TolerancePolicy) -> Self {
        self.tolerance = Some(policy);
        self
    }

    /// Require preservation and prohibit stores at outer coordinate zero.
    pub const fn protect_first(mut self) -> Self {
        self.protected = true;
        self
    }
}

impl<const R: usize> Tensor<Real, R> {
    pub const fn f32(shape: [u64; R]) -> Self {
        Self::new(Storage::F32, shape)
    }
    pub const fn bf16(shape: [u64; R]) -> Self {
        Self::new(Storage::Bf16, shape)
    }
    pub const fn f32_axes(shape: [Axis; R]) -> Self {
        Self::with_axes(Storage::F32, shape)
    }
    pub const fn bf16_axes(shape: [Axis; R]) -> Self {
        Self::with_axes(Storage::Bf16, shape)
    }
}

impl Tensor<Int, 0> {
    /// Declare a `u32` runtime scalar parameter bound to symbolic dimension `dim`.
    pub const fn dim_u32(dim: Dim) -> Self {
        Self {
            storage: Storage::U32,
            shape: [],
            binds_dim: Some(dim),
            range: None,
            tolerance: None,
            protected: false,
            element: PhantomData,
        }
    }
}

/// Numerical declarations shared across outputs, independent of program selection.
#[derive(Clone, Copy, Debug)]
pub struct Contract {
    pub mode: Mode,
    pub min_acc_dtype: Storage,
    pub require_finite: bool,
    pub default_tolerance: TolerancePolicy,
}

impl Contract {
    pub const fn exact_bits() -> Self {
        Self {
            mode: Mode::ExactBitwise,
            ..Self::algebraic(TolerancePolicy::ExactBits)
        }
    }

    pub const fn algebraic(default_tolerance: TolerancePolicy) -> Self {
        Self {
            mode: Mode::ExactAlgebraic,
            min_acc_dtype: Storage::F32,
            require_finite: true,
            default_tolerance,
        }
    }
}

/// Positions in separate declaration tables, never names or PTX parameter numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    Buffer(u32),
    Scalar(u32),
}

/// Old value of a readable argument.
#[derive(Clone, Copy)]
pub enum Input {}
/// New value of a writable result.
#[derive(Clone, Copy)]
pub enum Output {}

type Brand<'id> = PhantomData<fn(&'id ()) -> &'id ()>;

/// A typed interface position. Input and output may share one storage location.
#[derive(Clone, Copy)]
pub struct Port<'id, A, D, const R: usize> {
    field: &'id definition::Position,
    types: PhantomData<(A, D)>,
    brand: Brand<'id>,
}

impl<'id, A, D, const R: usize> Port<'id, A, D, R> {
    pub fn location(&self) -> Location {
        self.field.location
    }
    pub fn storage(&self) -> Storage {
        self.field.storage
    }
    pub fn math(&self) -> Reference<'id, D, R> {
        Reference {
            id: self.field.id,
            _brand: self.brand,
            element: PhantomData,
        }
    }
}

/// A value in the frozen graph. The ordinal alone does not identify its owner.
#[derive(Clone, Copy)]
pub struct Reference<'id, D, const R: usize> {
    id: ValueId,
    _brand: Brand<'id>,
    element: PhantomData<D>,
}

impl<D, const R: usize> Reference<'_, D, R> {
    pub fn id(&self) -> ValueId {
        self.id
    }
}

/// Opening an immutable interface never runs the math body again.
pub struct Frozen<F> {
    data: OpSpec,
    positions: Vec<definition::Position>,
    definition: PhantomData<fn() -> F>,
}

impl<F: definition::Function> Frozen<F> {
    pub fn data(&self) -> &OpSpec {
        &self.data
    }
    pub fn into_data(self) -> OpSpec {
        self.data
    }

    /// Open only positions belonging to this graph. A custom interface that
    /// projects a missing slot, wrong direction, rank or element is rejected.
    pub fn with<T>(&self, use_op: impl for<'id> FnOnce(F::Op<'id>) -> T) -> Result<T> {
        let scope = definition::Scope {
            positions: &self.positions,
            brand: PhantomData,
        };
        Ok(use_op(F::project(scope)?))
    }

    /// Start building a candidate multi-kernel [`GraphSpec`] against this untouched reference.
    pub fn graph_builder(&self) -> GraphBuilder<'_> {
        GraphBuilder::from_reference(self)
    }

    /// Start building a [`CutRegion`] projection against this untouched reference.
    pub fn cut_builder(&self) -> CutBuilder<'_> {
        CutBuilder::from_reference(self)
    }
}
