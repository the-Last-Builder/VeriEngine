use super::{Axis, CoreDy, Dim, Error, Result, Storage, ValueId, definition::Module};
use std::{
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Not, Range, Sub},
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
    pub(crate) shape: [Axis; R],
    source_buf: Option<u32>,
    element: PhantomData<D>,
}

/// A rank-`R` coordinate domain inside a `#[function]` body supporting
/// symbolic/concrete coordinates, constants, reductions, and weighted means.
#[derive(Clone, Copy)]
pub struct Domain<'m, const R: usize> {
    module: Module<'m>,
    axes: [Axis; R],
    ok: Result<()>,
}

pub(crate) fn same_axes<const R: usize>(a: [Axis; R], b: [Axis; R]) -> Result<()> {
    for i in 0..R {
        if a[i] != b[i] {
            return match (a[i], b[i]) {
                (Axis::Const(expected), Axis::Const(actual)) => Err(Error::Shape {
                    axis: i,
                    expected,
                    actual,
                }),
                _ => Err(Error::SymbolicShape { axis: i }),
            };
        }
    }
    Ok(())
}

impl<'m, const R: usize> Domain<'m, R> {
    /// Static or symbolic axes of this output domain.
    pub fn axes(self) -> [Axis; R] {
        self.axes
    }

    /// Mathematical coordinate along `axis` (`0 <= axis < R`).
    pub fn coord(self, axis: usize) -> Value<'m, Int, R> {
        let id = self.ok.and_then(|()| {
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            let axis_u32 = u32::try_from(axis).map_err(|_| Error::Capacity)?;
            self.module.push(Expr::Coord { axis: axis_u32 })
        });
        Value::new(self.module, self.axes, id)
    }

    /// Constant mathematical integer over this domain.
    pub fn int(self, int_val: i64) -> Value<'m, Int, R> {
        let id = self
            .ok
            .and_then(|()| self.module.push(Expr::IntLit { int_val }));
        Value::new(self.module, self.axes, id)
    }

    /// Constant exact dyadic real over this domain.
    pub fn dyadic(self, real_val: CoreDy) -> Value<'m, Real, R> {
        let id = self
            .ok
            .and_then(|()| self.module.push(Expr::RealLit { real_val }));
        Value::new(self.module, self.axes, id)
    }

    /// Zero real constant over this domain.
    pub fn zero(self) -> Value<'m, Real, R> {
        self.dyadic(CoreDy { m: 0, e: 0 })
    }

    /// Symbolic dimension expression (`Expr::Dim { id: d.id }`) over this domain.
    pub fn dim(self, d: Dim) -> Value<'m, Int, R> {
        let id = self.ok.and_then(|()| {
            self.module.register_dim(d)?;
            self.module.push(Expr::Dim { id: d.id })
        });
        Value::new(self.module, self.axes, id)
    }

    /// Extent of axis `axis` of this domain as an integer expression.
    pub fn extent(self, axis: usize) -> Value<'m, Int, R> {
        let id = self.ok.and_then(|()| {
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            self.module.push_axis_expr(self.axes[axis])
        });
        Value::new(self.module, self.axes, id)
    }

    /// Reduce `body(idx)` over `[0, hi)` using `kind` (`Sum`, `Max`, `Min`, ...).
    pub fn reduce_over(
        self,
        kind: ReduceKind,
        hi: Value<'m, Int, R>,
        body: impl FnOnce(Value<'m, Int, R>) -> Value<'m, Real, R>,
    ) -> Value<'m, Real, R> {
        let m = self.module;
        let result = self.ok.and_then(|()| {
            same_axes(self.axes, hi.shape)?;
            let lo = m.push(Expr::IntLit { int_val: 0 })?;
            let hi_id = hi.resolve()?;
            let body_id = m.bind(1, |index| {
                let idx = Value::new(m, self.axes, Ok(index));
                let val = body(idx);
                same_axes(self.axes, val.shape)?;
                val.resolve()
            })?;
            m.push(Expr::Reduce {
                kind,
                lo,
                hi: hi_id,
                body: body_id,
            })
        });
        Value::new(m, self.axes, result)
    }

    /// Ordered sum reduction `Reduce(Sum)` over `[0, hi)`.
    pub fn sum_over(
        self,
        hi: Value<'m, Int, R>,
        body: impl FnOnce(Value<'m, Int, R>) -> Value<'m, Real, R>,
    ) -> Value<'m, Real, R> {
        self.reduce_over(ReduceKind::Sum, hi, body)
    }

    /// Maximum reduction `Reduce(Max)` over `[0, hi)`.
    pub fn max_over(
        self,
        hi: Value<'m, Int, R>,
        body: impl FnOnce(Value<'m, Int, R>) -> Value<'m, Real, R>,
    ) -> Value<'m, Real, R> {
        self.reduce_over(ReduceKind::Max, hi, body)
    }

    /// Minimum reduction `Reduce(Min)` over `[0, hi)`.
    pub fn min_over(
        self,
        hi: Value<'m, Int, R>,
        body: impl FnOnce(Value<'m, Int, R>) -> Value<'m, Real, R>,
    ) -> Value<'m, Real, R> {
        self.reduce_over(ReduceKind::Min, hi, body)
    }

    /// Normalized weighted mean `sum_{j in 0..hi} (w(j) * v(j)) / sum_{j in 0..hi} w(j)`,
    /// sharing the exact `w(j)` node between numerator and denominator folds.
    pub fn weighted_mean(
        self,
        hi: Value<'m, Int, R>,
        step: impl FnOnce(Value<'m, Int, R>) -> (Value<'m, Real, R>, Value<'m, Real, R>),
    ) -> Value<'m, Real, R> {
        let m = self.module;
        let result = self.ok.and_then(|()| {
            same_axes(self.axes, hi.shape)?;
            let zero = m.push(Expr::RealLit {
                real_val: CoreDy { m: 0, e: 0 },
            })?;
            let lo = m.push(Expr::IntLit { int_val: 0 })?;
            let hi_id = hi.resolve()?;
            let (num_step, mass_step) = m.bind_pair(2, |index| {
                let j = Value::new(m, self.axes, Ok(index));
                let (w, val) = step(j);
                same_axes(self.axes, w.shape)?;
                same_axes(self.axes, val.shape)?;
                let w_id = w.resolve()?;
                let v_id = val.resolve()?;
                let num_acc = m.push(Expr::Local { depth: 1 })?;
                let num_term = m.push(Expr::Binary {
                    binary_op: BinaryOp::Mul,
                    lhs: w_id,
                    rhs: v_id,
                })?;
                let num_step = m.push(Expr::Binary {
                    binary_op: BinaryOp::Add,
                    lhs: num_acc,
                    rhs: num_term,
                })?;
                let mass_acc = m.push(Expr::Local { depth: 1 })?;
                let mass_step = m.push(Expr::Binary {
                    binary_op: BinaryOp::Add,
                    lhs: mass_acc,
                    rhs: w_id,
                })?;
                Ok((num_step, mass_step))
            })?;
            let num_fold = m.push(Expr::Fold {
                init: zero,
                lo,
                hi: hi_id,
                step: num_step,
            })?;
            let mass_fold = m.push(Expr::Fold {
                init: zero,
                lo,
                hi: hi_id,
                step: mass_step,
            })?;
            m.push(Expr::Binary {
                binary_op: BinaryOp::Div,
                lhs: num_fold,
                rhs: mass_fold,
            })
        });
        Value::new(m, self.axes, result)
    }
}

impl<'m, D, const R: usize> Value<'m, D, R> {
    pub(crate) fn new(module: Module<'m>, shape: [Axis; R], id: Result<ValueId>) -> Self {
        Self {
            module,
            owner: module.owner(),
            id,
            shape,
            source_buf: None,
            element: PhantomData,
        }
    }

    pub(crate) fn from_input(
        module: Module<'m>,
        shape: [Axis; R],
        source_buf: Option<u32>,
        id: Result<ValueId>,
    ) -> Self {
        Self {
            module,
            owner: module.owner(),
            id,
            shape,
            source_buf,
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

    /// Return the static or symbolic axis extents of this value.
    pub fn axes(self) -> [Axis; R] {
        self.shape
    }

    /// Return the extent of `axis` (panics if `axis >= R`).
    pub fn axis(self, axis: usize) -> Axis {
        self.shape[axis]
    }

    /// Return the concrete positive length of `axis`, or `None` if symbolic or out of range.
    pub fn const_axis(self, axis: usize) -> Option<u64> {
        match self.shape.get(axis).copied()? {
            Axis::Const(val) => Some(val),
            Axis::Sym(_) => None,
        }
    }

    /// Open a coordinate [`Domain`] of rank `OUT` with the given static/symbolic `axes`.
    pub fn domain<const OUT: usize>(self, axes: [Axis; OUT]) -> Domain<'m, OUT> {
        let ok = self.check().and_then(|_| self.module.register_axes(&axes));
        Domain {
            module: self.module,
            axes,
            ok,
        }
    }

    /// Mathematical coordinate along `axis` (`0 <= axis < R`) in this tensor's domain.
    pub fn coord(self, axis: usize) -> Value<'m, Int, R> {
        let id = self.check().and_then(|_| {
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            let axis_u32 = u32::try_from(axis).map_err(|_| Error::Capacity)?;
            self.module.push(Expr::Coord { axis: axis_u32 })
        });
        Value::new(self.module, self.shape, id)
    }

    /// Materialize this tensor's `axis` extent (`IntLit` or `Dim`) over domain `dom`.
    pub fn extent<const OUT: usize>(
        self,
        axis: usize,
        dom: Domain<'m, OUT>,
    ) -> Value<'m, Int, OUT> {
        let id = self.check().and_then(|_| {
            dom.ok?;
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            self.module.push_axis_expr(self.shape[axis])
        });
        Value::new(self.module, dom.axes, id)
    }

    /// Index this rank-`R` tensor at explicit per-axis coordinates `coords` in an `OUT`-rank domain.
    /// Direct buffer inputs emit canonical row-major Horner `Expr::Read` nodes;
    /// derived tensors substitute coordinates simultaneously across their DAG.
    pub fn gather<const OUT: usize>(self, coords: [Value<'m, Int, OUT>; R]) -> Value<'m, D, OUT> {
        let m = self.module;
        if R == 0 {
            return Value::new(
                m,
                [Axis::Const(1); OUT],
                Err(Error::InvalidAxis { axis: 0 }),
            );
        }
        let out_shape = coords[0].shape;
        let result = (|| -> Result<ValueId> {
            let mut coord_ids = Vec::with_capacity(R);
            for coord in &coords {
                same_axes(out_shape, coord.shape)?;
                coord_ids.push(coord.resolve()?);
            }
            if let Some(buf) = self.source_buf {
                self.check()?;
                let mut index = coord_ids[0];
                for (&axis_ext, &coord_id) in self.shape[1..].iter().zip(&coord_ids[1..]) {
                    let stride = m.push_axis_expr(axis_ext)?;
                    let mul = m.push(Expr::Binary {
                        binary_op: BinaryOp::Mul,
                        lhs: index,
                        rhs: stride,
                    })?;
                    index = m.push(Expr::Binary {
                        binary_op: BinaryOp::Add,
                        lhs: mul,
                        rhs: coord_id,
                    })?;
                }
                m.push(Expr::Read { buf, index })
            } else {
                let id = self.resolve()?;
                m.subst_coords(id, &coord_ids)
            }
        })();
        Value::new(m, out_shape, result)
    }

    /// Broadcast a tensor whose `axis` has extent `1` to match `like`,
    /// fixing any coordinate read on `axis` inside `self` to `0`.
    pub fn broadcast_axis_like<T>(self, axis: usize, like: Value<'m, T, R>) -> Self {
        let m = self.module;
        let result = self.resolve().and_then(|id| {
            like.check()?;
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            for i in 0..R {
                if i == axis {
                    if self.shape[i] != Axis::Const(1) {
                        return match self.shape[i] {
                            Axis::Const(actual) => Err(Error::Shape {
                                axis: i,
                                expected: 1,
                                actual,
                            }),
                            Axis::Sym(_) => Err(Error::SymbolicShape { axis: i }),
                        };
                    }
                } else if self.shape[i] != like.shape[i] {
                    return match (like.shape[i], self.shape[i]) {
                        (Axis::Const(expected), Axis::Const(actual)) => Err(Error::Shape {
                            axis: i,
                            expected,
                            actual,
                        }),
                        _ => Err(Error::SymbolicShape { axis: i }),
                    };
                }
            }
            let axis_u32 = u32::try_from(axis).map_err(|_| Error::Capacity)?;
            let zero = m.push(Expr::IntLit { int_val: 0 })?;
            m.subst_coord(id, axis_u32, zero)
        });
        Self::new(m, like.shape, result)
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
            same_axes(self.shape, rhs.shape)?;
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

    pub fn not_equal(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Ne)
    }
}

impl<'m, D, const R: usize> Value<'m, D, R>
where
    D: Element,
{
    pub fn less(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Lt)
    }
    pub fn less_eq(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Le)
    }
    pub fn greater(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Gt)
    }
    pub fn greater_eq(self, rhs: Self) -> Value<'m, Bool, R> {
        self.binary(rhs, BinaryOp::Ge)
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
    pub fn and(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::And)
    }
    pub fn or(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Or)
    }
    pub fn select<D>(self, yes: Value<'m, D, R>, no: Value<'m, D, R>) -> Value<'m, D, R> {
        let result = self.resolve().and_then(|cond| {
            same_axes(self.shape, yes.shape)?;
            same_axes(self.shape, no.shape)?;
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

    /// Rank-polymorphic sequential fold over `[0, hi)` starting from `self`.
    pub fn fold_to(
        self,
        hi: Value<'m, Int, R>,
        step: impl FnOnce(Value<'m, Int, R>, Self) -> Self,
    ) -> Self {
        let m = self.module;
        let result = self.resolve().and_then(|init| {
            same_axes(self.shape, hi.shape)?;
            let lo = m.push(Expr::IntLit { int_val: 0 })?;
            let hi_id = hi.resolve()?;
            let step_id = m.bind(2, |index| {
                let idx = Value::new(m, self.shape, Ok(index));
                let acc = Self::new(m, self.shape, Ok(m.push(Expr::Local { depth: 1 })?));
                let next = step(idx, acc);
                same_axes(self.shape, next.shape)?;
                next.resolve()
            })?;
            m.push(Expr::Fold {
                init,
                lo,
                hi: hi_id,
                step: step_id,
            })
        });
        Self::new(m, self.shape, result)
    }

    /// Rank-polymorphic sequential fold over `[lo, hi)` starting from `self`.
    pub fn fold_range(
        self,
        lo: Value<'m, Int, R>,
        hi: Value<'m, Int, R>,
        step: impl FnOnce(Value<'m, Int, R>, Self) -> Self,
    ) -> Self {
        let m = self.module;
        let result = self.resolve().and_then(|init| {
            same_axes(self.shape, lo.shape)?;
            same_axes(self.shape, hi.shape)?;
            let lo_id = lo.resolve()?;
            let hi_id = hi.resolve()?;
            let step_id = m.bind(2, |index| {
                let idx = Value::new(m, self.shape, Ok(index));
                let acc = Self::new(m, self.shape, Ok(m.push(Expr::Local { depth: 1 })?));
                let next = step(idx, acc);
                same_axes(self.shape, next.shape)?;
                next.resolve()
            })?;
            m.push(Expr::Fold {
                init,
                lo: lo_id,
                hi: hi_id,
                step: step_id,
            })
        });
        Self::new(m, self.shape, result)
    }

    /// Reduce `self` along `axis` (`0 <= axis < R`) using `kind`, replacing axis `axis` with `1`.
    pub fn reduce_axis(self, kind: ReduceKind, axis: usize) -> Self {
        let m = self.module;
        let mut out_shape = self.shape;
        if axis < R {
            out_shape[axis] = Axis::Const(1);
        }
        let result = self.check().and_then(|_| {
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            let axis_u32 = u32::try_from(axis).map_err(|_| Error::Capacity)?;
            let lo = m.push(Expr::IntLit { int_val: 0 })?;
            let hi = m.push_axis_expr(self.shape[axis])?;
            let body = m.bind(1, |idx| {
                let lifted = self.resolve()?;
                m.subst_coord(lifted, axis_u32, idx)
            })?;
            m.push(Expr::Reduce { kind, lo, hi, body })
        });
        Self::new(m, out_shape, result)
    }

    /// Seedless ordered sum along `axis`, replacing axis `axis` with `1`.
    pub fn reduce_sum_axis(self, axis: usize) -> Self {
        self.reduce_axis(ReduceKind::Sum, axis)
    }

    /// Seedless maximum along `axis`, replacing axis `axis` with `1`.
    pub fn reduce_max_axis(self, axis: usize) -> Self {
        self.reduce_axis(ReduceKind::Max, axis)
    }

    /// Seedless minimum along `axis`, replacing axis `axis` with `1`.
    pub fn reduce_min_axis(self, axis: usize) -> Self {
        self.reduce_axis(ReduceKind::Min, axis)
    }

    /// Exact arithmetic mean along `axis`, replacing axis `axis` with `1`.
    pub fn reduce_mean_axis(self, axis: usize) -> Self {
        let sum = self.reduce_sum_axis(axis);
        let m = self.module;
        let result = sum.resolve().and_then(|sum_id| {
            if axis >= R {
                return Err(Error::InvalidAxis { axis });
            }
            let width_int = m.push_axis_expr(self.shape[axis])?;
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

impl<'m, D> Value<'m, D, 1> {
    /// The zero-based coordinate of each element in this vector's domain.
    /// This is a mathematical index, not a load from the vector.
    pub fn indices(self) -> Value<'m, Int, 1> {
        match self.shape[0] {
            Axis::Const(extent) => self.indices_in(extent),
            Axis::Sym(_) => self.coord(0),
        }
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
        Value::new(self.module, [Axis::Const(extent)], id)
    }

    /// Evaluate this vector expression at `index` for each coordinate of the
    /// index vector. The index must be defined and in the producer's domain
    /// even when its formula is constant. Captured locals remain unchanged.
    pub fn at(self, index: Value<'m, Int, 1>) -> Self {
        let result = self.resolve().and_then(|value| {
            let Axis::Const(extent) = self.shape[0] else {
                return Err(Error::SymbolicShape { axis: 0 });
            };
            self.module.push(Expr::At {
                value,
                extent,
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
                same_axes(self.shape, next.shape)?;
                next.resolve()
            })?;
            m.push(Expr::Fold { init, lo, hi, step })
        });
        Self::new(m, self.shape, result)
    }

    /// Seedless ordered sum of all elements, as a one-element vector.
    pub fn sum(self) -> Self {
        self.reduce_sum([Axis::Const(1)], || {
            self.module.push_axis_expr(self.shape[0])
        })
    }

    /// Inclusive ordered sum through each output coordinate, with no seed.
    pub fn prefix_sum(self) -> Self {
        self.reduce_sum(self.shape, || {
            let i = self.indices();
            (i + i.integer_like(1)).resolve()
        })
    }

    fn reduce_sum(self, shape: [Axis; 1], end: impl FnOnce() -> Result<ValueId>) -> Self {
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
        self.broadcast_axis_like(1, like)
    }

    /// Broadcast a `[1, width]` rank-2 value across rows to `[rows, width]`, fixing
    /// any axis-0 coordinate read inside `self` to row `0`.
    pub fn broadcast_rows_like<T>(self, like: Value<'m, T, 2>) -> Self {
        self.broadcast_axis_like(0, like)
    }
}

impl<'m> Value<'m, Real, 2> {
    /// Seedless ordered sum along axis 1 of a `[rows, width]` matrix, yielding `[rows, 1]`.
    pub fn row_sum(self) -> Self {
        self.reduce_sum_axis(1)
    }

    /// Exact row-wise arithmetic mean `row_sum(self) / width`, yielding `[rows, 1]`.
    pub fn row_mean(self) -> Self {
        self.reduce_mean_axis(1)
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
impl<const R: usize> Div for Value<'_, Real, R> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.binary(rhs, BinaryOp::Div)
    }
}
impl<D: Element, const R: usize> Neg for Value<'_, D, R> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(UnaryOp::Neg)
    }
}
impl<const R: usize> Not for Value<'_, Bool, R> {
    type Output = Self;
    fn not(self) -> Self {
        self.unary(UnaryOp::Not)
    }
}
impl<const R: usize> Add<CoreDy> for Value<'_, Real, R> {
    type Output = Self;
    fn add(self, rhs: CoreDy) -> Self {
        self + self.dyadic_like(rhs)
    }
}
impl<const R: usize> Sub<CoreDy> for Value<'_, Real, R> {
    type Output = Self;
    fn sub(self, rhs: CoreDy) -> Self {
        self - self.dyadic_like(rhs)
    }
}
impl<const R: usize> Mul<CoreDy> for Value<'_, Real, R> {
    type Output = Self;
    fn mul(self, rhs: CoreDy) -> Self {
        self * self.dyadic_like(rhs)
    }
}
impl<const R: usize> Div<CoreDy> for Value<'_, Real, R> {
    type Output = Self;
    fn div(self, rhs: CoreDy) -> Self {
        self / self.dyadic_like(rhs)
    }
}
