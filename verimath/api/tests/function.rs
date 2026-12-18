#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::cell::Cell;
use verimath::{
    Contract, CoreDy, Error, Int, Location, Real, Storage, Tensor, TolerancePolicy, ToleranceScale,
    Value, function,
};
use verimath_model::opspec::{Access, BinaryOp, Expr};

thread_local! { static BUILDS: Cell<u32> = const { Cell::new(0) }; }

#[function(outputs(squared))]
fn square(x: Value<Real, 1>) -> Value<Real, 1> {
    x * x
}

#[function(outputs(y, next = state))]
fn advance(x: Value<Real, 1>, state: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    BUILDS.set(BUILDS.get() + 1);
    let sum = x + state;
    (square(sum), sum)
}

#[function(outputs(z))]
fn offset(x: Value<Real, 2>, bias: Value<Int, 0>) -> Value<Real, 2> {
    x + bias.real().broadcast_like(x) + CoreDy { m: 1, e: -24 }
}

fn tolerance() -> TolerancePolicy {
    TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e: -24 },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    }
}

#[test]
fn old_and_new_share_storage_but_not_values() {
    BUILDS.set(0);
    let v = Tensor::f32([16]);
    let op = advance::freeze(
        advance::Tensors {
            x: v,
            state: v.protect_first(),
            y: v.tolerance(tolerance()),
        },
        Contract::algebraic(TolerancePolicy::ExactBits),
    )
    .unwrap();
    let s = op.data();
    assert_eq!(s.effects.access, [Access::In, Access::InOut, Access::Out]);
    assert_eq!(s.effects.null_slot_protected, [false, true, false]);
    assert_eq!(s.numerics.output_tolerance, [None, None, Some(tolerance())]);
    assert_eq!(s.math.outputs[0].target, 2);
    assert_eq!(s.math.outputs[1].target, 1);
    for _ in 0..2 {
        op.with(|p| {
            let ports = p.ports();
            let math = p.math();
            assert_eq!(ports.state.location(), Location::Buffer(1));
            assert_eq!(ports.state.location(), ports.next.location());
            assert_eq!(ports.y.location(), Location::Buffer(2));
            assert_eq!(math.y.id(), s.math.outputs[0].body);
            assert_eq!(math.next.id(), s.math.outputs[1].body);
            assert_ne!(math.state.id(), math.next.id());
            assert_eq!(
                s.math.nodes[math.next.id().node as usize],
                Expr::Binary {
                    binary_op: BinaryOp::Add,
                    lhs: math.x.id(),
                    rhs: math.state.id(),
                }
            );
            assert_eq!(
                s.math.nodes[math.y.id().node as usize],
                Expr::Binary {
                    binary_op: BinaryOp::Mul,
                    lhs: math.next.id(),
                    rhs: math.next.id(),
                }
            );
        });
    }
    assert_eq!(BUILDS.get(), 1);
}

#[test]
fn scalar_and_buffer_ordinals_are_distinct_and_indexing_is_row_major() {
    let op = offset::freeze(
        offset::Tensors {
            x: Tensor::bf16([3, 5]),
            bias: Tensor::new(Storage::I32, []),
            z: Tensor::f32([3, 5]),
        },
        Contract::algebraic(tolerance()),
    )
    .unwrap();
    let nodes = &op.data().math.nodes;
    op.with(|p| {
        assert_eq!(p.ports().x.location(), Location::Buffer(0));
        assert_eq!(p.ports().bias.location(), Location::Scalar(0));
        assert_eq!(p.ports().x.storage(), Storage::Bf16);
        assert_eq!(p.ports().z.storage(), Storage::F32);
        let node = |v: verimath::ValueId| nodes[v.node as usize];
        let Expr::Read { buf: 0, index } = node(p.math().x.id()) else {
            panic!("missing old tensor")
        };
        let Expr::Binary {
            binary_op: BinaryOp::Add,
            lhs: row,
            rhs: col,
        } = node(index)
        else {
            panic!("missing column")
        };
        let Expr::Binary {
            binary_op: BinaryOp::Mul,
            lhs: i,
            rhs: stride,
        } = node(row)
        else {
            panic!("missing stride")
        };
        assert_eq!(node(i), Expr::Coord { axis: 0 });
        assert_eq!(node(stride), Expr::Length { buf: 0, axis: 1 });
        assert_eq!(node(col), Expr::Coord { axis: 1 });
        assert_eq!(node(p.math().bias.id()), Expr::Scalar { id: 0 });
        let Expr::Binary { rhs, .. } = node(p.math().z.id()) else {
            panic!("missing exact offset")
        };
        assert_eq!(
            node(rhs),
            Expr::RealLit {
                real_val: CoreDy { m: 1, e: -24 }
            }
        );
    });
}

#[test]
fn reject_shape_conflicts_and_misplaced_storage_contracts() {
    let v = Tensor::f32([3]);
    let bad = |x, state, y| {
        advance::freeze(advance::Tensors { x, state, y }, Contract::exact_bits()).err()
    };
    let wrong = Some(Error::Shape {
        axis: 0,
        expected: 3,
        actual: 4,
    });
    assert_eq!(bad(v, Tensor::f32([4]), v), wrong);
    assert_eq!(
        bad(v, v, Tensor::f32([4])),
        Some(Error::Shape {
            axis: 0,
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        bad(v, Tensor::f32([0]), v),
        Some(Error::EmptyAxis { axis: 0 })
    );
    assert_eq!(
        bad(Tensor::new(Storage::U32, [3]), v, v),
        Some(Error::InvalidElement {
            storage: Storage::U32
        })
    );
    assert_eq!(bad(v.protect_first(), v, v), Some(Error::InvalidProtection));
    assert_eq!(bad(v, v, v.protect_first()), Some(Error::InvalidProtection));
    assert_eq!(
        bad(v.tolerance(tolerance()), v, v),
        Some(Error::InvalidInputPolicy)
    );
}
