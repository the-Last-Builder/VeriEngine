//! Expansion support for `#[function]`. None of these operations certifies input data.
mod bindings;

use super::*;
use crate::value::{Element, same_axes};
use std::cell::RefCell;
use std::collections::BTreeMap;
use verimath_model::opspec::{
    Access, BinaryOp, BufferDecl, DimBound, Domain as SpecDomain, Effects, Expr, Extent, Math,
    Numerics, OutputDef, ScalarDecl,
};

// Positions are appended by Module, never returned to expansion code. In
// particular, there is no unbranded field another definition can rebind.
pub(crate) struct Position {
    pub(crate) location: Location,
    pub(crate) storage: Storage,
    pub(crate) id: ValueId,
    rank: usize,
    output: bool,
}

#[derive(Clone, Copy)]
pub struct Scope<'id> {
    pub(crate) positions: &'id [Position],
    pub(crate) brand: Brand<'id>,
}

impl<'id> Scope<'id> {
    fn project<A, D: Element, const R: usize>(
        self,
        slot: usize,
        output: bool,
    ) -> Result<Port<'id, A, D, R>> {
        let field = self
            .positions
            .get(slot)
            .filter(|p| p.output == output && p.rank == R && D::accepts(p.storage))
            .ok_or(Error::InvalidPosition { slot })?;
        Ok(Port {
            field,
            brand: self.brand,
            types: PhantomData,
        })
    }

    pub fn input<D: Element, const R: usize>(self, slot: usize) -> Result<Port<'id, Input, D, R>> {
        self.project(slot, false)
    }

    pub fn output<D: Element, const R: usize>(
        self,
        slot: usize,
    ) -> Result<Port<'id, Output, D, R>> {
        self.project(slot, true)
    }
}

/// Project a concrete signature position from the author's lexical scope.
/// The generated module does not reinterpret element types or const expressions.
pub trait Slot<const I: usize> {
    type Tensor;
    type Port<'id>: Copy;
    type Reference<'id>;
}

pub trait Function {
    type Op<'id>;
    fn project<'id>(scope: Scope<'id>) -> Result<Self::Op<'id>>;
}

#[derive(Clone, Copy)]
pub struct Module<'m> {
    data: &'m RefCell<OpSpec>,
    positions: &'m RefCell<Vec<Position>>,
    bindings: &'m RefCell<bindings::Bindings>,
    dim_defs: &'m RefCell<BTreeMap<u32, DimBound>>,
    reserved_used: &'m RefCell<Option<Vec<bool>>>,
    _brand: Brand<'m>,
}

/// Keep all mutation local, including when a Rust helper exits early.
pub fn define<F: Function>(
    contract: Contract,
    body: impl for<'m> FnOnce(Module<'m>) -> Result<()>,
) -> Result<Frozen<F>> {
    let data = RefCell::new(OpSpec {
        domain: SpecDomain {
            dims: vec![],
            scalars: vec![],
            buffers: vec![],
            constraints: vec![],
        },
        math: Math {
            nodes: vec![],
            outputs: vec![],
        },
        numerics: Numerics {
            mode: contract.mode,
            min_acc_dtype: contract.min_acc_dtype,
            require_finite: contract.require_finite,
            default_tolerance: Some(contract.default_tolerance),
            output_tolerance: vec![],
        },
        effects: Effects {
            access: vec![],
            null_slot_protected: vec![],
        },
    });
    let positions = RefCell::new(Vec::new());
    let dim_defs = RefCell::new(BTreeMap::new());
    let reserved_used = RefCell::new(None);
    body(Module {
        data: &data,
        positions: &positions,
        bindings: &RefCell::default(),
        dim_defs: &dim_defs,
        reserved_used: &reserved_used,
        _brand: PhantomData,
    })?;
    if let Some(used) = reserved_used.into_inner() {
        for (slot, filled) in used.into_iter().enumerate() {
            if !filled {
                return Err(Error::InvalidBufferSlot {
                    slot: ordinal(slot)?,
                });
            }
        }
    }
    let mut data = data.into_inner();
    let dims_map = dim_defs.into_inner();
    if let Some(&max_id) = dims_map.keys().next_back() {
        let mut dims = Vec::with_capacity((max_id as usize).saturating_add(1));
        for id in 0..=max_id {
            let Some(&bound) = dims_map.get(&id) else {
                return Err(Error::InvalidDim { dim_id: id });
            };
            dims.push(bound);
        }
        data.domain.dims = dims;
    }
    for (i, access) in data.effects.access.iter().enumerate() {
        if *access == Access::In && data.numerics.output_tolerance[i].is_some() {
            return Err(Error::InvalidInputPolicy);
        }
        if *access != Access::InOut && data.effects.null_slot_protected[i] {
            return Err(Error::InvalidProtection);
        }
    }
    Ok(Frozen {
        data,
        positions: positions.into_inner(),
        definition: PhantomData,
    })
}

fn ordinal(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::Capacity)
}

pub(crate) fn validate_dim(d: Dim) -> Result<()> {
    if d.min == 0 || d.min > d.max || d.multiple_of == 0 {
        return Err(Error::InvalidDim { dim_id: d.id });
    }
    Ok(())
}

pub(crate) fn validate_axis(axis: usize, ext: Axis) -> Result<()> {
    match ext {
        Axis::Const(0) => Err(Error::EmptyAxis { axis }),
        Axis::Const(_) => Ok(()),
        Axis::Sym(d) => validate_dim(d),
    }
}

impl<D: Element, const R: usize> Tensor<D, R> {
    fn validate(&self) -> Result<()> {
        if !D::accepts(self.storage) {
            return Err(Error::InvalidElement {
                storage: self.storage,
            });
        }
        for (axis, &ext) in self.shape.iter().enumerate() {
            validate_axis(axis, ext)?;
        }
        if let Some(d) = self.binds_dim {
            if R != 0 || self.storage != Storage::U32 {
                return Err(Error::InvalidDim { dim_id: d.id });
            }
            validate_dim(d)?;
        }
        Ok(())
    }
}

impl<'m> Module<'m> {
    pub(crate) fn push(self, expr: Expr) -> Result<ValueId> {
        let mut data = self.data.borrow_mut();
        let node = ordinal(data.math.nodes.len())?;
        data.math.nodes.push(expr);
        Ok(ValueId { node, output: 0 })
    }

    pub(crate) fn register_dim(self, d: Dim) -> Result<()> {
        validate_dim(d)?;
        let bound = d.bound();
        let mut dims = self.dim_defs.borrow_mut();
        if let Some(&prev) = dims.get(&d.id) {
            if prev != bound {
                return Err(Error::InvalidDim { dim_id: d.id });
            }
        } else {
            dims.insert(d.id, bound);
        }
        Ok(())
    }

    pub(crate) fn register_axes(self, axes: &[Axis]) -> Result<()> {
        for (axis, &ext) in axes.iter().enumerate() {
            validate_axis(axis, ext)?;
            if let Axis::Sym(d) = ext {
                self.register_dim(d)?;
            }
        }
        Ok(())
    }

    pub(crate) fn push_u64_expr(self, val: u64) -> Result<ValueId> {
        if let Ok(int_val) = i64::try_from(val) {
            return self.push(Expr::IntLit { int_val });
        }
        let lhs = self.push(Expr::IntLit {
            int_val: (val & i64::MAX as u64) as i64,
        })?;
        let rhs = self.push(Expr::IntLit { int_val: i64::MIN })?;
        self.push(Expr::Binary {
            binary_op: BinaryOp::Sub,
            lhs,
            rhs,
        })
    }

    pub(crate) fn push_axis_expr(self, ext: Axis) -> Result<ValueId> {
        match ext {
            Axis::Const(val) => self.push_u64_expr(val),
            Axis::Sym(d) => {
                self.register_dim(d)?;
                self.push(Expr::Dim { id: d.id })
            }
        }
    }

    /// Pre-allocate `count` buffer slots for explicit `buffers(...)` slot ordering.
    pub fn reserve_buffers(self, count: usize) -> Result<()> {
        let mut s = self.data.borrow_mut();
        let mut used = self.reserved_used.borrow_mut();
        if used.is_some() || !s.domain.buffers.is_empty() {
            return Err(Error::InvalidBufferSlot { slot: 0 });
        }
        s.domain.buffers.resize_with(count, || BufferDecl {
            dtype: Storage::F32,
            shape: vec![],
            value_range: None,
            elem_invariant: None,
        });
        s.effects.access.resize(count, Access::In);
        s.effects.null_slot_protected.resize(count, false);
        s.numerics.output_tolerance.resize(count, None);
        *used = Some(vec![false; count]);
        Ok(())
    }

    fn buffer<D, const R: usize>(
        self,
        slot: Option<u32>,
        tensor: Tensor<D, R>,
        access: Access,
    ) -> Result<u32> {
        self.register_axes(&tensor.shape)?;
        let decl = BufferDecl {
            dtype: tensor.storage,
            shape: tensor
                .shape
                .map(|ext| match ext {
                    Axis::Const(val) => Extent::Const { val },
                    Axis::Sym(d) => Extent::Dim { dim_id: d.id },
                })
                .into(),
            value_range: tensor.range,
            elem_invariant: None,
        };
        let mut s = self.data.borrow_mut();
        let mut reserved = self.reserved_used.borrow_mut();
        match (slot, reserved.as_mut()) {
            (Some(slot_id), Some(used)) => {
                let idx = slot_id as usize;
                if idx >= used.len() || used[idx] {
                    return Err(Error::InvalidBufferSlot { slot: slot_id });
                }
                used[idx] = true;
                s.domain.buffers[idx] = decl;
                s.effects.access[idx] = access;
                s.effects.null_slot_protected[idx] = tensor.protected;
                s.numerics.output_tolerance[idx] = tensor.tolerance;
                Ok(slot_id)
            }
            (None, None) => {
                let buf = ordinal(s.domain.buffers.len())?;
                s.domain.buffers.push(decl);
                s.effects.access.push(access);
                s.effects.null_slot_protected.push(tensor.protected);
                s.numerics.output_tolerance.push(tensor.tolerance);
                Ok(buf)
            }
            (Some(slot_id), None) => Err(Error::InvalidBufferSlot { slot: slot_id }),
            (None, Some(_)) => Err(Error::InvalidBufferSlot { slot: 0 }),
        }
    }

    // Row-major indexing uses mathematical integers. No host shape product or wrapping cast.
    fn read(self, buf: u32, rank: usize) -> Result<ValueId> {
        let mut index = self.push(Expr::Coord { axis: 0 })?;
        for i in 1..rank {
            let axis = ordinal(i)?;
            let rhs = self.push(Expr::Length { buf, axis })?;
            let lhs = self.push(Expr::Binary {
                binary_op: BinaryOp::Mul,
                lhs: index,
                rhs,
            })?;
            let rhs = self.push(Expr::Coord { axis })?;
            index = self.push(Expr::Binary {
                binary_op: BinaryOp::Add,
                lhs,
                rhs,
            })?;
        }
        self.push(Expr::Read { buf, index })
    }

    pub fn input<D: Element, const R: usize>(
        self,
        tensor: Tensor<D, R>,
    ) -> Result<Value<'m, D, R>> {
        self.input_at(None, tensor)
    }

    pub fn input_at<D: Element, const R: usize>(
        self,
        slot: Option<u32>,
        tensor: Tensor<D, R>,
    ) -> Result<Value<'m, D, R>> {
        tensor.validate()?;
        let (location, id, source_buf) = if R == 0 {
            if let Some(s) = slot {
                return Err(Error::InvalidBufferSlot { slot: s });
            }
            if tensor.protected {
                return Err(Error::InvalidProtection);
            }
            if tensor.tolerance.is_some() {
                return Err(Error::InvalidInputPolicy);
            }
            if let Some(d) = tensor.binds_dim {
                self.register_dim(d)?;
            }
            let id = {
                let mut s = self.data.borrow_mut();
                let id = ordinal(s.domain.scalars.len())?;
                s.domain.scalars.push(ScalarDecl {
                    dtype: tensor.storage,
                    binds_dim: tensor.binds_dim.map(|d| d.id),
                    positive: false,
                    value_range: tensor.range,
                });
                id
            };
            (Location::Scalar(id), self.push(Expr::Scalar { id })?, None)
        } else {
            let buf = self.buffer(slot, tensor, Access::In)?;
            (Location::Buffer(buf), self.read(buf, R)?, Some(buf))
        };
        self.positions.borrow_mut().push(Position {
            location,
            storage: tensor.storage,
            id,
            rank: R,
            output: false,
        });
        Ok(Value::from_input(self, tensor.shape, source_buf, Ok(id)))
    }

    pub fn output<D: Element, const R: usize>(
        self,
        tensor: Tensor<D, R>,
        result: Value<'m, D, R>,
    ) -> Result<()> {
        self.output_at(None, tensor, result)
    }

    pub fn output_at<D: Element, const R: usize>(
        self,
        slot: Option<u32>,
        tensor: Tensor<D, R>,
        result: Value<'m, D, R>,
    ) -> Result<()> {
        tensor.validate()?;
        if R == 0 {
            return Err(Error::ScalarOutput);
        }
        if tensor.range.is_some() {
            return Err(Error::OutputRange);
        }
        let body = result.output_id()?;
        same_axes(tensor.shape, result.shape)?;
        let target = self.buffer(slot, tensor, Access::Out)?;
        self.data
            .borrow_mut()
            .math
            .outputs
            .push(OutputDef { target, body });
        self.positions.borrow_mut().push(Position {
            location: Location::Buffer(target),
            storage: tensor.storage,
            id: body,
            rank: R,
            output: true,
        });
        Ok(())
    }

    pub fn update<D: Element, const R: usize>(
        self,
        old: Value<'m, D, R>,
        result: Value<'m, D, R>,
    ) -> Result<()> {
        let body = result.output_id()?;
        same_axes(old.shape, result.shape)?;
        let id = old.output_id()?;
        let mut s = self.data.borrow_mut();
        let Expr::Read { buf, .. } = s.math.nodes[id.node as usize] else {
            return Err(Error::InvalidUpdate);
        };
        // Only input creation produces a direct read. A computed selection,
        // even one with the identity index, is an At rather than a port.
        let access = &mut s.effects.access[buf as usize];
        if *access != Access::In {
            return Err(Error::InvalidUpdate);
        }
        *access = Access::InOut;
        s.math.outputs.push(OutputDef { target: buf, body });
        self.positions.borrow_mut().push(Position {
            location: Location::Buffer(buf),
            storage: s.domain.buffers[buf as usize].dtype,
            id: body,
            rank: R,
            output: true,
        });
        Ok(())
    }
}
