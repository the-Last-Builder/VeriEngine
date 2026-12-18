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
        })
        .unwrap();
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
    })
    .unwrap();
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

mod scoped {
    use verimath::{Int as Index, Real as Element};
    const RANK: usize = 1;

    pub mod inner {
        use verimath::{CoreDy, Value, function};
        type Here = super::Element;
        use verimath::Real as Math;
        use verimath::Real as Definition;
        type Op = super::Element;
        type Ports = super::Element;
        type Tensors = super::Element;
        enum Name {
            Ok,
        }
        use Name::Ok;

        #[function(outputs(sum))]
        pub fn combine(
            a: Value<Math, 1>,
            b: Value<Definition, 1>,
            c: Value<Ports, 1>,
            d: Value<Op, 1>,
        ) -> Value<Tensors, 1> {
            let _ = Ok;
            a + b + c + d
        }

        #[function(outputs(y))]
        /// A callable with the same name as the generated constructor.
        #[inline]
        pub fn freeze(
            x: Value<super::Element, { super::RANK }>,
            a: Value<self::Here, 1>,
            bias: Value<super::Element, 0>,
        ) -> Value<self::Here, 1> {
            bias.broadcast_like(x + a)
        }

        #[function(outputs(y))]
        pub fn contract(x: Value<Here, 1>, a: Value<Here, 1>) -> Value<Here, 1> {
            (x + a).dyadic_like(CoreDy { m: 1, e: -2 })
        }

        #[function(outputs(y))]
        pub fn integer(
            x: Value<super::Index, 1>,
            a: Value<super::Index, 1>,
        ) -> Value<super::Index, 1> {
            (x + a).integer_like(7)
        }
    }
}

#[test]
fn shape_sources_propagate_errors_across_broadcasts_and_literals() {
    use scoped::inner::{contract, freeze, integer};
    let policy = Contract::exact_bits();
    let x = Tensor::f32([3]);
    let wrong = Some(Error::Shape {
        axis: 0,
        expected: 3,
        actual: 4,
    });
    use scoped::inner::combine;
    let sum = combine::freeze(
        combine::Tensors {
            a: x,
            b: x,
            c: x,
            d: x,
            sum: x,
        },
        policy,
    )
    .unwrap();
    sum.with(|op| assert_eq!(op.ports().sum.location(), Location::Buffer(4)))
        .unwrap();
    let inputs = |a| freeze::Tensors {
        x,
        a,
        bias: Tensor::f32([]),
        y: x,
    };
    let projected = freeze::freeze(inputs(x), policy).unwrap();
    projected
        .with(|p| assert_eq!(p.math().bias.id(), p.math().y.id()))
        .unwrap();
    let a = Tensor::f32([4]);
    assert_eq!(freeze::freeze(inputs(a), policy).err(), wrong);
    assert_eq!(
        contract::freeze(contract::Tensors { x, a, y: x }, policy).err(),
        wrong
    );
    let i = |n| Tensor::new(Storage::U32, [n]);
    assert_eq!(
        integer::freeze(
            integer::Tensors {
                x: i(3),
                a: i(4),
                y: i(3)
            },
            policy
        )
        .err(),
        wrong
    );
}
