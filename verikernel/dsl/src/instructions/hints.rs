use super::{Def, Owner};
use crate::{
    HintScope, OwnedTrack, Projection, Reg32, RegF32, Represents, ScopedRepresents, TargetSlice,
    TrackBinding,
};
use std::marker::PhantomData;
use verimath::{BinaryOp, CoreDy, Expr, Real, Reference, UnaryOp, ValueId};

/// Static statement and scope handle captured during kernel authoring for
/// attaching advisory [`ReadsFrom`] and [`Track`] hints without mutating PTX.
///
/// ```compile_fail
/// use verikernel::{HintSite, Kernel};
/// fn foreign<'a, 'b>(k: &mut Kernel<'a>, site: HintSite<'b>) {
///     k.hint_reads_from(site, site, 1, 0);
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HintSite<'k> {
    pub(super) statement: u32,
    pub(super) scope: HintScope,
    pub(super) owner: Owner<'k>,
}

impl<'k> HintSite<'k> {
    /// Zero-based statement ordinal within this site's static scope.
    pub fn statement(self) -> u32 {
        self.statement
    }

    /// Static program scope (`TopLevel`, `LoopHeader`, or `LoopBody`) of this site.
    pub fn scope(self) -> HintScope {
        self.scope
    }
}

/// Build one observation suggestion without inserting an instruction or allocating a register.
pub struct Hint<'a, 'k> {
    pub(super) result: Def<'k, RegF32>,
    pub(super) observations: &'a mut Vec<Represents>,
    pub(super) scoped: &'a mut Vec<ScopedRepresents>,
    pub(super) nested: &'a mut bool,
}

impl<'k> Hint<'_, 'k> {
    /// Suggest equality of a top-level ideal F32 result and one rank-1 frozen math element.
    pub fn represents(self, value: Reference<'k, Real, 1>, [index]: [u32; 1]) {
        let Some(statement) = self.result.statement else {
            *self.nested = true;
            return;
        };
        self.observations.push(Represents {
            statement,
            result: RegF32 {
                id: self.result.reg.id,
            },
            value: value.id(),
            index,
        });
    }

    /// Suggest equality of a scoped F32 result (`TopLevel`, `LoopHeader`, or `LoopBody`)
    /// and a frozen math value at concrete rank-1 coordinate `index`.
    pub fn represents_point<const R: usize>(self, value: Reference<'k, Real, R>, index: u32) {
        self.push_scoped(value.id(), TargetSlice::Point { index });
    }

    /// Suggest equality of a scoped F32 result (`TopLevel`, `LoopHeader`, or `LoopBody`)
    /// and a frozen math value at the active symbolic thread coordinate.
    pub fn represents_symbolic<const R: usize>(self, value: Reference<'k, Real, R>) {
        self.push_scoped(value.id(), TargetSlice::SymbolicCoord);
    }

    /// Suggest equality of a scoped F32 loop-header or exit carry and the recurrence
    /// prefix `[0..iv)` of a frozen `Reduce`/`Fold` math value.
    pub fn represents_prefix<const R: usize>(
        self,
        value: Reference<'k, Real, R>,
        iv: Def<'k, Reg32>,
    ) {
        self.push_scoped(
            value.id(),
            TargetSlice::RecurrencePrefix {
                iv: Reg32 { id: iv.reg.id },
            },
        );
    }

    fn push_scoped(self, value: ValueId, slice: TargetSlice) {
        let Some((statement, scope)) = self.result.hint_site else {
            *self.nested = true;
            return;
        };
        self.scoped.push(ScopedRepresents {
            statement,
            scope,
            result: RegF32 {
                id: self.result.reg.id,
            },
            value,
            slice,
        });
    }
}

/// Lifetime-branded expression handle inside a [`TrackBuilder`] loop-invariant DAG.
///
/// ```compile_fail
/// use verikernel::{TrackBuilder, TrackExpr};
/// fn foreign<'a, 'b>(t: &mut TrackBuilder<'a>, x: TrackExpr<'b>) -> TrackExpr<'a> {
///     t.neg(x)
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TrackExpr<'k> {
    id: ValueId,
    owner: Owner<'k>,
}

impl<'k> TrackExpr<'k> {
    /// Topological node identifier within the hint-local `Track` DAG.
    pub fn id(self) -> ValueId {
        self.id
    }
}

/// Pure, read-only builder for a hint-local `Track` loop-header invariant DAG.
/// Emits zero PTX instructions and never mutates the physical kernel body.
pub struct TrackBuilder<'k> {
    loop_statement: u32,
    bindings: Vec<TrackBinding>,
    nodes: Vec<Expr>,
    owner: Owner<'k>,
}

impl<'k> TrackBuilder<'k> {
    pub(super) fn new(loop_statement: u32) -> Self {
        Self {
            loop_statement,
            bindings: Vec::new(),
            nodes: Vec::new(),
            owner: PhantomData,
        }
    }

    pub(super) fn finish(self, root: TrackExpr<'k>) -> OwnedTrack {
        OwnedTrack {
            loop_statement: self.loop_statement,
            bindings: self.bindings,
            nodes: self.nodes,
            root: root.id,
        }
    }

    fn push(&mut self, expr: Expr) -> TrackExpr<'k> {
        let node = self.nodes.len() as u32;
        self.nodes.push(expr);
        TrackExpr {
            id: ValueId { node, output: 0 },
            owner: PhantomData,
        }
    }

    /// Bind an F32 register definition with `projection` (`Ideal`, `Decoded`, or `Bits`).
    pub fn reg(&mut self, def: Def<'k, RegF32>, projection: Projection) -> TrackExpr<'k> {
        let id = self.bindings.len() as u32;
        self.bindings.push(TrackBinding::Register {
            reg: RegF32 { id: def.reg.id },
            projection,
        });
        self.push(Expr::Scalar { id })
    }

    /// Bind an approved value from the frozen operator math graph at the active coordinate.
    pub fn spec_value<const R: usize>(&mut self, value: Reference<'k, Real, R>) -> TrackExpr<'k> {
        let id = self.bindings.len() as u32;
        self.bindings
            .push(TrackBinding::SpecValue { value: value.id() });
        self.push(Expr::Scalar { id })
    }

    /// Constant boolean literal node in the hint-local DAG.
    pub fn bool_lit(&mut self, value: bool) -> TrackExpr<'k> {
        self.push(Expr::BoolLit { bool_val: value })
    }

    /// Constant mathematical integer literal node in the hint-local DAG.
    pub fn int(&mut self, value: i64) -> TrackExpr<'k> {
        self.push(Expr::IntLit { int_val: value })
    }

    /// Constant exact dyadic real `mantissa * 2^exponent` in the hint-local DAG.
    pub fn dyadic(&mut self, mantissa: i128, exponent: i64) -> TrackExpr<'k> {
        self.push(Expr::RealLit {
            real_val: CoreDy {
                m: mantissa,
                e: exponent,
            },
        })
    }

    /// Arithmetic negation (`-arg`).
    pub fn neg(&mut self, arg: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Unary {
            unary_op: UnaryOp::Neg,
            arg: arg.id,
        })
    }

    /// Arithmetic sum (`lhs + rhs`).
    pub fn add(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Add,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Arithmetic difference (`lhs - rhs`).
    pub fn sub(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Sub,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Arithmetic product (`lhs * rhs`).
    pub fn mul(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Mul,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Exact real quotient (`lhs / rhs`).
    pub fn div(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Div,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Equality predicate (`lhs == rhs`).
    pub fn eq(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Eq,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Strict less-than predicate (`lhs < rhs`).
    pub fn lt(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Lt,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Less-than-or-equal predicate (`lhs <= rhs`).
    pub fn le(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Le,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Strict greater-than predicate (`lhs > rhs`).
    pub fn gt(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Gt,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Greater-than-or-equal predicate (`lhs >= rhs`).
    pub fn ge(&mut self, lhs: TrackExpr<'k>, rhs: TrackExpr<'k>) -> TrackExpr<'k> {
        self.push(Expr::Binary {
            binary_op: BinaryOp::Ge,
            lhs: lhs.id,
            rhs: rhs.id,
        })
    }

    /// Conditional selection (`if cond { then_expr } else { else_expr }`).
    pub fn select(
        &mut self,
        cond: TrackExpr<'k>,
        then_expr: TrackExpr<'k>,
        else_expr: TrackExpr<'k>,
    ) -> TrackExpr<'k> {
        self.push(Expr::If {
            cond: cond.id,
            then_expr: then_expr.id,
            else_expr: else_expr.id,
        })
    }
}
