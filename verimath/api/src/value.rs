use super::{CoreDy, Error, Result, Storage, ValueId, definition::Module};
use std::{
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Sub},
};
use verimath_model::opspec::{BinaryOp, Expr, UnaryOp};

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
    pub(crate) id: Result<ValueId>,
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
            id,
            shape,
            element: PhantomData,
        }
    }

    fn unary<T>(self, unary_op: UnaryOp) -> Value<'m, T, R> {
        Value::new(
            self.module,
            self.shape,
            self.id
                .and_then(|arg| self.module.push(Expr::Unary { unary_op, arg })),
        )
    }

    fn binary<T>(self, rhs: Self, binary_op: BinaryOp) -> Value<'m, T, R> {
        let result = self.id.and_then(|lhs| {
            let id = rhs.id?;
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
        Value::new(self.module, like.shape, like.id.and(self.id))
    }
}

impl<'m, const R: usize> Value<'m, Bool, R> {
    pub fn select<D>(self, yes: Value<'m, D, R>, no: Value<'m, D, R>) -> Value<'m, D, R> {
        let result = self.id.and_then(|cond| {
            same_shape(self.shape, yes.shape)?;
            same_shape(self.shape, no.shape)?;
            self.module.push(Expr::If {
                cond,
                then_expr: yes.id?,
                else_expr: no.id?,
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
            self.id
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
            self.id
                .and_then(|_| self.module.push(Expr::RealLit { real_val })),
        )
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
