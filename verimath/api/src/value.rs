use super::{CoreDy, Error, Result, Storage, ValueId, definition::Module};
use std::{
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Range, Sub},
};
use verimath_model::opspec::{BinaryOp, Expr, ReduceKind, UnaryOp};

/// Unbounded mathematical integers, not wrapping storage arithmetic.
#[derive(Clone, Copy)]
pub enum Int {}
/// Ideal reals. A storage conversion is an explicit operation.
#[derive(Clone, Copy)]
pub enum Real {}
/// Predicates have no implicit numeric conversion.
#[derive(Clone, Copy)]
pub enum Bool {}

/// Only the two numeric element kinds have physical input/output declarations.
pub trait Element: Copy {
    fn accepts(storage: Storage) -> bool;
}

impl Element for Int {
    fn accepts(storage: Storage) -> bool {
        matches!(
            storage,
            Storage::U8 | Storage::U16 | Storage::U32 | Storage::I32 | Storage::U64
        )
    }
}
impl Element for Real {
    fn accepts(storage: Storage) -> bool {
        !Int::accepts(storage)
    }
}

/// One definition in the current module, evaluated at the output coordinates.
/// Reusing or passing a value copies a handle, never an expression subtree.
#[derive(Clone, Copy)]
pub struct Value<'m, D, const R: usize> {
    module: Module<'m>,
    owner: Option<u32>,
    id: Result<ValueId>,
    pub(crate) shape: [u64; R],
    element: PhantomData<D>,
}

pub(crate) fn same_shape<const R: usize>(a: [u64; R], b: [u64; R]) -> Result<()> {
    if let Some(axis) = (0..R).find(|&i| a[i] != b[i]) {
        return Err(Error::Shape {
            axis,
            expected: a[axis],
            actual: b[axis],
        });
    }
    Ok(())
}

impl<'m, D, const R: usize> Value<'m, D, R> {
    pub(crate) fn new(module: Module<'m>, shape: [u64; R], id: Result<ValueId>) -> Self {
        Self {
            module,
            owner: module.owner(),
            id,
            shape,
            element: PhantomData,
        }
    }

    pub(crate) fn output_id(&self) -> Result<ValueId> {
        if self.owner.is_some() {
            return Err(Error::InvalidBinding);
        }
        self.id
    }

    // Even shape-only uses of a local must respect its lexical lifetime.
    fn check(&self) -> Result<u32> {
        self.id?;
        self.module.shift(self.owner)
    }

    fn resolve(&self) -> Result<ValueId> {
        self.module.lift(self.id?, self.check()?)
    }

    fn unary<T>(self, unary_op: UnaryOp) -> Value<'m, T, R> {
        Value::new(
            self.module,
            self.shape,
            self.resolve()
                .and_then(|arg| self.module.push(Expr::Unary { unary_op, arg })),
        )
    }

    fn binary<T>(self, rhs: Self, binary_op: BinaryOp) -> Value<'m, T, R> {
        let result = self.resolve().and_then(|lhs| {
            let id = rhs.resolve()?;
            same_shape(self.shape, rhs.shape)?;
            self.module.push(Expr::Binary {
                binary_op,
                lhs,
                rhs: id,
            })
        });
        Value::new(self.module, self.shape, result)
    }

    pub fn equal(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Eq)
    }
}

impl<'m, D, const R: usize> Value<'m, D, R>
where
    D: Element,
{
    pub fn less(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Lt)
    }
    pub fn min(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Min)
    }
    pub fn max(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Max)
    }
    pub fn abs(self) -> Self {
        self.unary(UnaryOp::Abs)
    }
}

impl<'m, D> Value<'m, D, 0> {
    /// A scalar has no coordinate dependencies. Broadcasting does not copy its definition.
    pub fn broadcast_like<T, const R: usize>(self, like: Value<'m, T, R>) -> Value<'m, D, R> {
        Value::new(
            self.module,
            like.shape,
            like.check().and_then(|_| self.resolve()),
        )
    }
}

impl<'m, const R: usize> Value<'m, Bool, R> {
    pub fn select<D>(self, yes: Value<'m, D, R>, no: Value<'m, D, R>) -> Value<'m, D, R> {
        let result = self.resolve().and_then(|cond| {
            same_shape(self.shape, yes.shape)?;
            same_shape(self.shape, no.shape)?;
            self.module.push(Expr::If {
                cond,
                then_expr: yes.resolve()?,
                else_expr: no.resolve()?,
            })
        });
        Value::new(self.module, self.shape, result)
    }
}

impl<'m, const R: usize> Value<'m, Int, R> {
    pub fn real(self) -> Value<'m, Real, R> {
        self.unary(UnaryOp::ToReal)
    }
    pub fn floor_div(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::FloorDiv)
    }
    pub fn floor_mod(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Mod)
    }
    pub fn integer_like(self, int_val: i64) -> Self {
        Self::new(
            self.module,
            self.shape,
            self.check()
                .and_then(|_| self.module.push(Expr::IntLit { int_val })),
        )
    }
}

impl<'m, const R: usize> Value<'m, Real, R> {
    pub fn exp(self) -> Self {
        self.unary(UnaryOp::Exp)
    }
    pub fn log(self) -> Self {
        self.unary(UnaryOp::Log)
    }
    pub fn sqrt(self) -> Self {
        self.unary(UnaryOp::Sqrt)
    }
    pub fn rsqrt(self) -> Self {
        self.unary(UnaryOp::Rsqrt)
    }
    pub fn floor(self) -> Value<'m, Int, R> {
        self.unary(UnaryOp::Floor)
    }
    pub fn dyadic_like(self, real_val: CoreDy) -> Self {
        Self::new(
            self.module,
            self.shape,
            self.check()
                .and_then(|_| self.module.push(Expr::RealLit { real_val })),
        )
    }
}

impl<'m, D> Value<'m, D, 1> {
    /// The zero-based coordinate of each element in this vector's domain.
    /// This is a mathematical index, not a load from the vector.
    pub fn indices(self) -> Value<'m, Int, 1> {
        let extent = self.shape[0];
        self.indices_in(extent)
    }

    /// Coordinates in an independent, nonempty result domain. The receiver
    /// supplies the lexical context, not a tensor argument of this length.
    pub fn indices_in(self, extent: u64) -> Value<'m, Int, 1> {
        let id = self.check().and_then(|_| {
            if extent == 0 {
                return Err(Error::EmptyAxis { axis: 0 });
            }
            self.module.push(Expr::Coord { axis: 0 })
        });
        Value::new(self.module, [extent], id)
    }

    /// Evaluate this vector expression at `index` for each coordinate of the
    /// index vector. The index must be defined and in the producer's domain
    /// even when its formula is constant. Captured locals remain unchanged.
    pub fn at(self, index: Value<'m, Int, 1>) -> Self {
        let result = self.resolve().and_then(|value| {
            self.module.push(Expr::At {
                value,
                extent: self.shape[0],
                index: index.resolve()?,
            })
        });
        Self::new(self.module, index.shape, result)
    }
}

impl<'m> Value<'m, Real, 1> {
    /// At each coordinate, start from `self` and apply `step(index, accumulator)`
    /// in increasing order over the half-open range. The closure builds one
    /// shared step, even for equal (seed only) or reversed (undefined) bounds.
    /// Values created inside it may be captured by nested steps but cannot
    /// escape the closure. Use `x.at(index)` to read another coordinate.
    pub fn fold(
        self,
        range: Range<i64>,
        step: impl FnOnce(Value<'m, Int, 1>, Self) -> Self,
    ) -> Self {
        let m = self.module;
        let result = self.resolve().and_then(|init| {
            let lo = m.push(Expr::IntLit {
                int_val: range.start,
            })?;
            let hi = m.push(Expr::IntLit { int_val: range.end })?;
            let step = m.bind(2, |index| {
                let index = Value::new(m, self.shape, Ok(index));
                let acc = Self::new(m, self.shape, Ok(m.push(Expr::Local { depth: 1 })?));
                let next = step(index, acc);
                same_shape(self.shape, next.shape)?;
                next.resolve()
            })?;
            m.push(Expr::Fold { init, lo, hi, step })
        });
        Self::new(m, self.shape, result)
    }

    /// Seedless ordered sum of all elements, as a one-element vector.
    pub fn sum(self) -> Self {
        self.reduce_sum([1], || {
            let n = self.shape[0];
            if let Ok(int_val) = i64::try_from(n) {
                return self.module.push(Expr::IntLit { int_val });
            }
            // Tensor lengths are u64. Form the high bit in mathematical
            // integers instead of truncating the extent to a signed literal.
            let lhs = self.module.push(Expr::IntLit {
                int_val: (n & i64::MAX as u64) as i64,
            })?;
            let rhs = self.module.push(Expr::IntLit { int_val: i64::MIN })?;
            self.module.push(Expr::Binary {
                binary_op: BinaryOp::Sub,
                lhs,
                rhs,
            })
        })
    }

    /// Inclusive ordered sum through each output coordinate, with no seed.
    pub fn prefix_sum(self) -> Self {
        self.reduce_sum(self.shape, || {
            let i = self.indices();
            (i + i.integer_like(1)).resolve()
        })
    }

    fn reduce_sum(self, shape: [u64; 1], end: impl FnOnce() -> Result<ValueId>) -> Self {
        let m = self.module;
        let result = self.check().and_then(|_| {
            let lo = m.push(Expr::IntLit { int_val: 0 })?;
            let hi = end()?;
            let body = m.bind(1, |index| {
                self.at(Value::new(m, shape, Ok(index))).resolve()
            })?;
            m.push(Expr::Reduce {
                kind: ReduceKind::Sum,
                lo,
                hi,
                body,
            })
        });
        Self::new(m, shape, result)
    }
}

impl<'m, D> Value<'m, D, 2> {
    /// Broadcast a `[rows, 1]` rank-2 value across columns to `[rows, width]`, fixing
    /// any axis-1 coordinate read inside `self` to column `0`.
    pub fn broadcast_cols_like<T>(self, like: Value<'m, T, 2>) -> Self {
        let m = self.module;
        let result = self.resolve().and_then(|id| {
            like.check()?;
            if self.shape[0] != like.shape[0] {
                return Err(Error::Shape {
                    axis: 0,
                    expected: like.shape[0],
                    actual: self.shape[0],
                });
            }
            if self.shape[1] != 1 {
                return Err(Error::Shape {
                    axis: 1,
                    expected: 1,
                    actual: self.shape[1],
                });
            }
            let zero = m.push(Expr::IntLit { int_val: 0 })?;
            m.subst_coord(id, 1, zero)
        });
        Self::new(m, like.shape, result)
    }

    /// Broadcast a `[1, width]` rank-2 value across rows to `[rows, width]`, fixing
    /// any axis-0 coordinate read inside `self` to row `0`.
    pub fn broadcast_rows_like<T>(self, like: Value<'m, T, 2>) -> Self {
        let m = self.module;
        let result = self.resolve().and_then(|id| {
            like.check()?;
            if self.shape[0] != 1 {
                return Err(Error::Shape {
                    axis: 0,
                    expected: 1,
                    actual: self.shape[0],
                });
            }
            if self.shape[1] != like.shape[1] {
                return Err(Error::Shape {
                    axis: 1,
                    expected: like.shape[1],
                    actual: self.shape[1],
                });
            }
            let zero = m.push(Expr::IntLit { int_val: 0 })?;
            m.subst_coord(id, 0, zero)
        });
        Self::new(m, like.shape, result)
    }
}

impl<'m> Value<'m, Real, 2> {
    /// Seedless ordered sum along axis 1 of a `[rows, width]` matrix, yielding `[rows, 1]`.
    pub fn row_sum(self) -> Self {
        let m = self.module;
        let width = self.shape[1];
        let out_shape = [self.shape[0], 1];
        let result = self.check().and_then(|_| {
            let lo = m.push(Expr::IntLit { int_val: 0 })?;
            let hi = if let Ok(int_val) = i64::try_from(width) {
                m.push(Expr::IntLit { int_val })?
            } else {
                let lhs = m.push(Expr::IntLit {
                    int_val: (width & i64::MAX as u64) as i64,
                })?;
                let rhs = m.push(Expr::IntLit { int_val: i64::MIN })?;
                m.push(Expr::Binary {
                    binary_op: BinaryOp::Sub,
                    lhs,
                    rhs,
                })?
            };
            let body = m.bind(1, |col_idx| {
                let lifted = self.resolve()?;
                m.subst_coord(lifted, 1, col_idx)
            })?;
            m.push(Expr::Reduce {
                kind: ReduceKind::Sum,
                lo,
                hi,
                body,
            })
        });
        Self::new(m, out_shape, result)
    }

    /// Exact row-wise arithmetic mean `row_sum(self) / width`, yielding `[rows, 1]`.
    pub fn row_mean(self) -> Self {
        let sum = self.row_sum();
        let m = self.module;
        let width = self.shape[1];
        let result = sum.resolve().and_then(|sum_id| {
            let width_int = if let Ok(int_val) = i64::try_from(width) {
                m.push(Expr::IntLit { int_val })?
            } else {
                let lhs = m.push(Expr::IntLit {
                    int_val: (width & i64::MAX as u64) as i64,
                })?;
                let rhs = m.push(Expr::IntLit { int_val: i64::MIN })?;
                m.push(Expr::Binary {
                    binary_op: BinaryOp::Sub,
                    lhs,
                    rhs,
                })?
            };
            let width_real = m.push(Expr::Unary {
                unary_op: UnaryOp::ToReal,
                arg: width_int,
            })?;
            m.push(Expr::Binary {
                binary_op: BinaryOp::Div,
                lhs: sum_id,
                rhs: width_real,
            })
        });
        Self::new(m, sum.shape, result)
    }
}

impl<D: Element, const R: usize> Add for Value<'_, D, R> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Add)
    }
}
impl<D: Element, const R: usize> Sub for Value<'_, D, R> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Sub)
    }
}
impl<D: Element, const R: usize> Mul for Value<'_, D, R> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Mul)
    }
}
impl<D: Element, const R: usize> Neg for Value<'_, D, R> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(UnaryOp::Neg)
    }
}
impl<const R: usize> Div for Value<'_, Real, R> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Div)
    }
}
impl<const R: usize> Add<CoreDy> for Value<'_, Real, R> {
    type Output = Self;
    fn add(self, rhs: CoreDy) -> Self {
        self + self.dyadic_like(rhs)
    }
}
impl<const R: usize> Mul<CoreDy> for Value<'_, Real, R> {
    type Output = Self;
    fn mul(self, rhs: CoreDy) -> Self {
        self * self.dyadic_like(rhs)
    }
}
