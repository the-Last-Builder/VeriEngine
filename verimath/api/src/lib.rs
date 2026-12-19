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
pub use value::{Bool, Int, Real, Value};
pub use verimath_macros::function;
pub use verimath_model::graph::{
    CallBinding, CallCut, CutInputSpec, CutOutputOverride, CutRegion, GraphSpec, SlotDecl,
    SlotKind, StateTransition,
};
pub use verimath_model::opspec::{Mode, OpSpec, Storage, TolerancePolicy, ToleranceScale, ValueId};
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
    Shape {
        axis: usize,
        expected: u64,
        actual: u64,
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

/// Static storage for an ideal `D` tensor. Rank zero denotes a scalar input.
#[derive(Clone, Copy, Debug)]
pub struct Tensor<D, const R: usize> {
    storage: Storage,
    shape: [u64; R],
    range: Option<CoreValueRange>,
    tolerance: Option<TolerancePolicy>,
    protected: bool,
    element: PhantomData<D>,
}

impl<D, const R: usize> Tensor<D, R> {
    /// Element compatibility is checked when the declaration is consumed.
    pub const fn new(storage: Storage, shape: [u64; R]) -> Self {
        Self {
            storage,
            shape,
            range: None,
            tolerance: None,
            protected: false,
            element: PhantomData,
        }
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
