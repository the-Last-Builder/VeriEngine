//! Expansion support for `#[function]`. None of these operations certifies input data.
use super::*;
use crate::value::{Element, same_shape};
use std::cell::RefCell;
use verimath_model::opspec::{
    Access, BinaryOp, BufferDecl, Domain, Effects, Expr, Extent, Math, Numerics, OutputDef,
    ScalarDecl,
};

#[derive(Clone, Copy)]
pub struct Field<A, D, const R: usize> {
    pub(crate) location: Location,
    pub(crate) storage: Storage,
    pub(crate) id: ValueId,
    types: PhantomData<(A, D)>,
}

#[derive(Clone, Copy)]
pub struct Scope<'id>(pub(crate) Brand<'id>);

impl<A, D, const R: usize> Field<A, D, R> {
    pub fn bind<'id>(self, scope: Scope<'id>) -> Port<'id, A, D, R> {
        Port {
            field: self,
            brand: scope.0,
        }
    }
}

/// Project a concrete signature position from the author's lexical scope.
/// The generated module does not reinterpret element types or const expressions.
pub trait Slot<const I: usize> {
    type Tensor;
    type Field;
    type Port<'id>: Copy;
    type Reference<'id>;
}

pub trait Function {
    type Op<'id>;
    fn project<'id>(&self, scope: Scope<'id>) -> Self::Op<'id>;
}

#[derive(Clone, Copy)]
pub struct Module<'m> {
    data: &'m RefCell<OpSpec>,
    _brand: Brand<'m>,
}

/// Keep all mutation local, including when a Rust helper exits early.
pub fn define<F: Function>(
    contract: Contract,
    body: impl for<'m> FnOnce(Module<'m>) -> Result<F>,
) -> Result<Frozen<F>> {
    let data = RefCell::new(OpSpec {
        domain: Domain {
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
    let definition = body(Module {
        data: &data,
        _brand: PhantomData,
    })?;
    let data = data.into_inner();
    for (i, access) in data.effects.access.iter().enumerate() {
        if *access == Access::In && data.numerics.output_tolerance[i].is_some() {
            return Err(Error::InvalidInputPolicy);
        }
        if *access != Access::InOut && data.effects.null_slot_protected[i] {
            return Err(Error::InvalidProtection);
        }
    }
    Ok(Frozen { data, definition })
}

fn ordinal(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::Capacity)
}

impl<D: Element, const R: usize> Tensor<D, R> {
    fn validate(&self) -> Result<()> {
        if !D::accepts(self.storage) {
            return Err(Error::InvalidElement {
                storage: self.storage,
            });
        }
        if let Some(axis) = self.shape.iter().position(|&v| v == 0) {
            return Err(Error::EmptyAxis { axis });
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

    fn buffer<D, const R: usize>(self, tensor: Tensor<D, R>, access: Access) -> Result<u32> {
        let mut s = self.data.borrow_mut();
        let buf = ordinal(s.domain.buffers.len())?;
        s.domain.buffers.push(BufferDecl {
            dtype: tensor.storage,
            shape: tensor.shape.map(|val| Extent::Const { val }).into(),
            value_range: tensor.range,
            elem_invariant: None,
        });
        s.effects.access.push(access);
        s.effects.null_slot_protected.push(tensor.protected);
        s.numerics.output_tolerance.push(tensor.tolerance);
        Ok(buf)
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
    ) -> Result<(Value<'m, D, R>, Field<Input, D, R>)> {
        tensor.validate()?;
        let (location, id) = if R == 0 {
            if tensor.protected {
                return Err(Error::InvalidProtection);
            }
            if tensor.tolerance.is_some() {
                return Err(Error::InvalidInputPolicy);
            }
            let id = {
                let mut s = self.data.borrow_mut();
                let id = ordinal(s.domain.scalars.len())?;
                s.domain.scalars.push(ScalarDecl {
                    dtype: tensor.storage,
                    binds_dim: None,
                    positive: false,
                    value_range: tensor.range,
                });
                id
            };
            (Location::Scalar(id), self.push(Expr::Scalar { id })?)
        } else {
            let buf = self.buffer(tensor, Access::In)?;
            (Location::Buffer(buf), self.read(buf, R)?)
        };
        Ok((
            Value::new(self, tensor.shape, Ok(id)),
            Field {
                location,
                storage: tensor.storage,
                id,
                types: PhantomData,
            },
        ))
    }

    pub fn output<D: Element, const R: usize>(
        self,
        tensor: Tensor<D, R>,
        result: Value<'m, D, R>,
    ) -> Result<Field<Output, D, R>> {
        tensor.validate()?;
        if R == 0 {
            return Err(Error::ScalarOutput);
        }
        if tensor.range.is_some() {
            return Err(Error::OutputRange);
        }
        let body = result.id?;
        same_shape(tensor.shape, result.shape)?;
        let target = self.buffer(tensor, Access::Out)?;
        self.data
            .borrow_mut()
            .math
            .outputs
            .push(OutputDef { target, body });
        Ok(Field {
            location: Location::Buffer(target),
            storage: tensor.storage,
            id: body,
            types: PhantomData,
        })
    }

    pub fn update<D: Element, const R: usize>(
        self,
        old: Value<'m, D, R>,
        result: Value<'m, D, R>,
    ) -> Result<Field<Output, D, R>> {
        let body = result.id?;
        same_shape(old.shape, result.shape)?;
        let mut s = self.data.borrow_mut();
        let Expr::Read { buf, .. } = s.math.nodes[old.id?.node as usize] else {
            return Err(Error::InvalidUpdate);
        };
        let access = &mut s.effects.access[buf as usize];
        if *access != Access::In {
            return Err(Error::InvalidUpdate);
        }
        *access = Access::InOut;
        s.math.outputs.push(OutputDef { target: buf, body });
        Ok(Field {
            location: Location::Buffer(buf),
            storage: s.domain.buffers[buf as usize].dtype,
            id: body,
            types: PhantomData,
        })
    }
}
