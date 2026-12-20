#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod attention;

use std::cell::Cell;
use verimath::{
    Contract, CoreDy, Error, Int, Location, Real, Storage, Tensor, TolerancePolicy, ToleranceScale,
    Value, function,
};
use verimath_model::opspec::{Access, BinaryOp, Expr, ReduceKind, ValueId};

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

#[function(outputs(total, running))]
fn reductions(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let term = square(x) + x;
    let product = term * term;
    (product.sum(), product.prefix_sum())
}

fn binary(nodes: &[Expr], id: ValueId, op: BinaryOp) -> (ValueId, ValueId) {
    let Expr::Binary {
        binary_op,
        lhs,
        rhs,
    } = nodes[id.node as usize]
    else {
        panic!("expected {op:?}")
    };
    assert_eq!(binary_op, op);
    (lhs, rhs)
}

fn reduction(nodes: &[Expr], id: ValueId) -> (ValueId, ValueId) {
    let Expr::Reduce {
        kind: ReduceKind::Sum,
        lo,
        hi,
        body,
    } = nodes[id.node as usize]
    else {
        panic!("expected seedless sum")
    };
    assert_eq!(nodes[lo.node as usize], Expr::IntLit { int_val: 0 });
    (hi, body)
}

fn applied(nodes: &[Expr], id: ValueId, len: u64, depth: u32) -> ValueId {
    let Expr::At {
        value,
        extent,
        index,
    } = nodes[id.node as usize]
    else {
        panic!("expected finite producer application")
    };
    assert_eq!(extent, len);
    assert_eq!(nodes[index.node as usize], Expr::Local { depth });
    value
}

fn input_read(nodes: &[Expr], id: ValueId, buffer: u32) {
    let Expr::Read { buf, index } = nodes[id.node as usize] else {
        panic!("expected input read")
    };
    assert_eq!(buf, buffer);
    assert_eq!(nodes[index.node as usize], Expr::Coord { axis: 0 });
}

#[test]
fn seedless_sums_reindex_a_shared_producer_once_per_binding() {
    let freeze = |n, total| {
        reductions::freeze(
            reductions::Tensors {
                x: Tensor::f32([n]),
                total: Tensor::f32([total]),
                running: Tensor::f32([n]),
            },
            Contract::exact_bits(),
        )
    };
    let op = freeze(17, 1).unwrap();
    let nodes = &op.data().math.nodes;
    op.with(|p| {
        let (end, body) = reduction(nodes, p.math().total.id());
        assert_eq!(nodes[end.node as usize], Expr::IntLit { int_val: 17 });
        let (through, prefix) = reduction(nodes, p.math().running.id());
        let (coord, one) = binary(nodes, through, BinaryOp::Add);
        assert_eq!(nodes[coord.node as usize], Expr::Coord { axis: 0 });
        assert_eq!(nodes[one.node as usize], Expr::IntLit { int_val: 1 });
        let producer = applied(nodes, body, 17, 0);
        assert_eq!(applied(nodes, prefix, 17, 0), producer);
        let (a, b) = binary(nodes, producer, BinaryOp::Mul);
        assert_eq!(a, b);
        let (squared, x) = binary(nodes, a, BinaryOp::Add);
        assert_eq!(binary(nodes, squared, BinaryOp::Mul), (x, x));
        input_read(nodes, x, 0);
    })
    .unwrap();
    assert_eq!(
        freeze(17, 17).err(),
        Some(Error::Shape {
            axis: 0,
            expected: 17,
            actual: 1,
        })
    );
    assert_eq!(freeze(0, 1).err(), Some(Error::EmptyAxis { axis: 0 }));

    let wide = freeze(u64::MAX, 1).unwrap();
    let math = &wide.data().math;
    let (hi, _) = reduction(&math.nodes, math.outputs[0].body);
    let (a, b) = binary(&math.nodes, hi, BinaryOp::Sub);
    let literal = |id: ValueId| {
        let Expr::IntLit { int_val } = math.nodes[id.node as usize] else {
            panic!("expected integer")
        };
        i128::from(int_val)
    };
    assert_eq!(literal(a) - literal(b), i128::from(u64::MAX));
}

#[function(outputs(y, empty, reversed))]
fn folds(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>, Value<Real, 1>) {
    let y = x.fold(0..17, |_, acc| acc + CoreDy { m: 1, e: -24 });
    let backwards = std::ops::Range { start: 2, end: -1 };
    (
        y,
        x.fold(3..3, |i, acc| acc + x.at(i)),
        x.fold(backwards, |_, acc| acc),
    )
}

#[test]
fn fold_keeps_the_seed_and_signed_range_even_without_trips() {
    let v = Tensor::f32([3]);
    let op = folds::freeze(
        folds::Tensors {
            x: v,
            y: v,
            empty: v,
            reversed: v,
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let nodes = &op.data().math.nodes;
    op.with(|p| {
        let m = p.math();
        let bounds = |id: ValueId, start, end| {
            let Expr::Fold { init, lo, hi, step } = nodes[id.node as usize] else {
                panic!("expected fold")
            };
            assert_eq!(init, m.x.id());
            assert_eq!(nodes[lo.node as usize], Expr::IntLit { int_val: start });
            assert_eq!(nodes[hi.node as usize], Expr::IntLit { int_val: end });
            step
        };
        let step = bounds(m.y.id(), 0, 17);
        let (acc, delta) = binary(nodes, step, BinaryOp::Add);
        assert_eq!(nodes[acc.node as usize], Expr::Local { depth: 1 });
        assert_eq!(
            nodes[delta.node as usize],
            Expr::RealLit {
                real_val: CoreDy { m: 1, e: -24 }
            }
        );
        let (_, read) = binary(nodes, bounds(m.empty.id(), 3, 3), BinaryOp::Add);
        input_read(nodes, applied(nodes, read, 3, 0), 0);
        bounds(m.reversed.id(), 2, -1);
    })
    .unwrap();
}

#[function(outputs(y))]
fn nested(seed: Value<Real, 1>, x: Value<Real, 1>) -> Value<Real, 1> {
    seed.fold(0..3, |i, acc| {
        let capture = x.at(i) + acc;
        capture.fold(0..2, |j, inner| {
            inner + ((seed + capture).prefix_sum().at(j) + capture)
        })
    })
}

#[test]
fn captures_shift_across_steps_and_sum_bodies_but_not_initializers_or_bounds() {
    let seed = Tensor::f32([2]);
    let op = nested::freeze(
        nested::Tensors {
            seed,
            x: Tensor::f32([3]),
            y: seed,
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let math = &op.data().math;
    let nodes = &math.nodes;
    let fold = |id: ValueId| {
        let Expr::Fold { init, step, .. } = nodes[id.node as usize] else {
            panic!("expected fold")
        };
        (init, step)
    };
    let capture = |id, depth| {
        let (read, acc) = binary(nodes, id, BinaryOp::Add);
        input_read(nodes, applied(nodes, read, 3, depth), 1);
        assert_eq!(nodes[acc.node as usize], Expr::Local { depth: depth + 1 });
    };
    let (_, outer) = fold(math.outputs[0].body);
    let (init, step) = fold(outer);
    capture(init, 0);
    let (inner, rest) = binary(nodes, step, BinaryOp::Add);
    assert_eq!(nodes[inner.node as usize], Expr::Local { depth: 1 });
    let (prefix, shifted) = binary(nodes, rest, BinaryOp::Add);
    capture(shifted, 2);
    let (hi, body) = reduction(nodes, applied(nodes, prefix, 2, 0));
    let (coord, _) = binary(nodes, hi, BinaryOp::Add);
    assert_eq!(nodes[coord.node as usize], Expr::Coord { axis: 0 });
    let (read, shifted_again) = binary(nodes, applied(nodes, body, 2, 0), BinaryOp::Add);
    input_read(nodes, read, 0);
    capture(shifted_again, 3);
}

#[function(outputs(total))]
fn folded_sum(x: Value<Real, 1>) -> Value<Real, 1> {
    x.fold(0..3, |_, acc| acc + x).sum()
}

#[test]
fn reindexing_keeps_internal_bindings_separate_from_the_selected_coordinate() {
    let op = folded_sum::freeze(
        folded_sum::Tensors {
            x: Tensor::f32([4]),
            total: Tensor::f32([1]),
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let math = &op.data().math;
    let nodes = &math.nodes;
    let (_, body) = reduction(nodes, math.outputs[0].body);
    let producer = applied(nodes, body, 4, 0);
    let Expr::Fold { init, step, .. } = nodes[producer.node as usize] else {
        panic!("expected producer fold")
    };
    input_read(nodes, init, 0);
    let (acc, x) = binary(nodes, step, BinaryOp::Add);
    assert_eq!(nodes[acc.node as usize], Expr::Local { depth: 1 });
    assert_eq!(x, init);
}

#[function(outputs(undefined, past_end))]
fn indexed_sum(x: Value<Real, 1>) -> (Value<Real, 1>, Value<Real, 1>) {
    let total = x.sum();
    let zero = x.floor().integer_like(0);
    (
        total.at(zero.floor_div(zero)),
        total.prefix_sum().at(zero.integer_like(1)),
    )
}

#[test]
fn closed_producers_retain_undefined_and_out_of_domain_indices() {
    let v = Tensor::f32([3]);
    let op = indexed_sum::freeze(
        indexed_sum::Tensors {
            x: v,
            undefined: v,
            past_end: v,
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let math = &op.data().math;
    let application = |output: usize| {
        let id = math.outputs[output].body;
        let Expr::At {
            value,
            extent: 1,
            index,
        } = math.nodes[id.node as usize]
        else {
            panic!("lost the producer's singleton domain")
        };
        reduction(&math.nodes, value);
        index
    };
    let (lhs, rhs) = binary(&math.nodes, application(0), BinaryOp::FloorDiv);
    assert_eq!(lhs, rhs);
    assert_eq!(math.nodes[lhs.node as usize], Expr::IntLit { int_val: 0 });
    assert_eq!(
        math.nodes[application(1).node as usize],
        Expr::IntLit { int_val: 1 }
    );
}

#[function(outputs(y))]
fn escaped(x: Value<Real, 1>) -> Value<Real, 1> {
    let mut saved = x;
    x.fold(0..1, |i, acc| {
        saved = x.less(acc).select(x, x.at(i));
        acc
    });
    x.fold(0..1, |_, acc| acc + saved)
}

#[function(outputs(y))]
fn leaked_index(x: Value<Real, 1>) -> Value<Real, 1> {
    let mut index = x.floor();
    x.fold(0..1, |i, acc| {
        index = i;
        acc
    });
    x.at(index)
}

#[function(outputs(y))]
fn wrong_step(x: Value<Real, 1>) -> Value<Real, 1> {
    x.fold(0..0, |_, acc| acc.sum())
}

fn interrupted(x: Value<Real, 1>) -> Value<Real, 1> {
    let mut saved = x;
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        x.fold(0..2, |_, acc| {
            saved = x + acc;
            panic!("abandoned step")
        })
    }));
    assert!(unwind.is_err());
    saved
}

#[function(outputs(y))]
fn reuse_after_panic(x: Value<Real, 1>) -> Value<Real, 1> {
    let saved = interrupted(x);
    x.fold(0..1, |_, acc| saved + acc)
}

#[function(outputs(y))]
fn recover(x: Value<Real, 1>) -> Value<Real, 1> {
    x.fold(0..2, |_, acc| {
        interrupted(acc);
        acc.fold(0..1, |_, inner| inner + acc)
    })
}

#[test]
fn step_ownership_survives_reuse_and_unwind() {
    let x = Tensor::f32([4]);
    let c = Contract::exact_bits();
    assert_eq!(
        escaped::freeze(escaped::Tensors { x, y: x }, c).err(),
        Some(Error::InvalidBinding)
    );
    assert_eq!(
        leaked_index::freeze(leaked_index::Tensors { x, y: x }, c).err(),
        Some(Error::InvalidBinding)
    );
    assert_eq!(
        reuse_after_panic::freeze(reuse_after_panic::Tensors { x, y: x }, c).err(),
        Some(Error::InvalidBinding)
    );
    assert_eq!(
        wrong_step::freeze(wrong_step::Tensors { x, y: x }, c).err(),
        Some(Error::Shape {
            axis: 0,
            expected: 4,
            actual: 1,
        })
    );
    let recovered = recover::freeze(recover::Tensors { x, y: x }, c).unwrap();
    let math = &recovered.data().math;
    let step = |id: ValueId| {
        let Expr::Fold { step, .. } = math.nodes[id.node as usize] else {
            panic!("expected fold")
        };
        step
    };
    let (_, outer) = binary(&math.nodes, step(step(math.outputs[0].body)), BinaryOp::Add);
    assert_eq!(math.nodes[outer.node as usize], Expr::Local { depth: 3 });
}

#[test]
fn expansion_cannot_export_an_open_body_or_update_via_a_gather() {
    let v = Tensor::f32([4]);
    let op = verimath::definition::define::<square::Definition>(Contract::exact_bits(), |m| {
        let x = m.input(v)?;
        let mut escaped = x;
        let result = x.fold(0..1, |_, acc| {
            assert_eq!(m.output(v, acc), Err(Error::InvalidBinding));
            assert_eq!(m.update(x, acc), Err(Error::InvalidBinding));
            escaped = acc;
            acc
        });
        assert_eq!(m.output(v, escaped), Err(Error::InvalidBinding));
        let literal = escaped.dyadic_like(CoreDy { m: 1, e: 0 });
        assert_eq!(m.output(v, literal), Err(Error::InvalidBinding));
        assert_eq!(
            m.output(v, x.at(escaped.indices())),
            Err(Error::InvalidBinding)
        );
        assert_eq!(
            m.update(x.at(x.indices()), result),
            Err(Error::InvalidUpdate)
        );
        assert_eq!(m.update(x.at(x.floor()), result), Err(Error::InvalidUpdate));
        m.output(v, result)
    })
    .unwrap();
    assert_eq!(op.data().effects.access, [Access::In, Access::Out]);
}

#[function(outputs(y))]
fn closed_chain(x: Value<Real, 1>) -> Value<Real, 1> {
    x.fold(0..1, |_, acc| {
        let mut y = x;
        for _ in 0..256 {
            y = y.sum();
        }
        (y + acc).sum()
    })
}

#[test]
fn sums_inside_a_fold_lift_the_capture_but_share_the_closed_producer() {
    let v = Tensor::f32([1]);
    let op =
        closed_chain::freeze(closed_chain::Tensors { x: v, y: v }, Contract::exact_bits()).unwrap();
    let math = &op.data().math;
    let nodes = &math.nodes;
    let Expr::Fold { step, init, .. } = nodes[math.outputs[0].body.node as usize] else {
        panic!("expected outer fold")
    };
    let (_, body) = reduction(nodes, step);
    let (mut y, acc) = binary(nodes, applied(nodes, body, 1, 0), BinaryOp::Add);
    assert_eq!(nodes[acc.node as usize], Expr::Local { depth: 2 });
    for _ in 0..256 {
        let (_, body) = reduction(nodes, y);
        y = applied(nodes, body, 1, 0);
    }
    assert_eq!(y, init);
}

#[function(outputs(y))]
fn pairwise(x: Value<Real, 1>, bias: Value<Real, 1>) -> Value<Real, 1> {
    let i = bias.indices();
    x.at(i + i) + bias
}

#[test]
fn a_gather_uses_the_index_shape_not_the_source_extent() {
    let v = Tensor::f32([4]);
    let op = pairwise::freeze(
        pairwise::Tensors {
            x: Tensor::f32([8]),
            bias: v,
            y: v,
        },
        Contract::exact_bits(),
    )
    .unwrap();
    let math = &op.data().math;
    let (a, _) = binary(&math.nodes, math.outputs[0].body, BinaryOp::Add);
    let Expr::At { extent, index, .. } = math.nodes[a.node as usize] else {
        panic!("expected finite gather")
    };
    assert_eq!(extent, 8);
    let (i, j) = binary(&math.nodes, index, BinaryOp::Add);
    assert_eq!(i, j);
    assert_eq!(math.nodes[i.node as usize], Expr::Coord { axis: 0 });
}

#[function(outputs(y))]
fn even(x: Value<Real, 1>) -> Value<Real, 1> {
    let i = x.indices_in(4);
    x.at(i + i)
}

#[test]
fn rectangular_gather_needs_no_shape_only_input() {
    let freeze = |n| {
        even::freeze(
            even::Tensors {
                x: Tensor::f32([8]),
                y: Tensor::f32([n]),
            },
            Contract::exact_bits(),
        )
    };
    let op = freeze(4).unwrap();
    let math = &op.data().math;
    let Expr::At { extent, index, .. } = math.nodes[math.outputs[0].body.node as usize] else {
        panic!("expected finite gather")
    };
    assert_eq!(extent, 8);
    let (i, j) = binary(&math.nodes, index, BinaryOp::Add);
    assert_eq!(i, j);
    assert_eq!(math.nodes[i.node as usize], Expr::Coord { axis: 0 });
    assert_eq!(
        freeze(8).err(),
        Some(Error::Shape {
            axis: 0,
            expected: 8,
            actual: 4,
        })
    );
}

#[function(outputs(y, z))]
fn rmsnorm_residual(
    x: Value<Real, 2>,
    r: Value<Real, 2>,
    w: Value<Real, 2>,
    eps: Value<Real, 0>,
) -> (Value<Real, 2>, Value<Real, 2>) {
    let h = x + r;
    let ms = (h * h).row_mean();
    let s = (ms + eps.broadcast_like(ms)).rsqrt();
    let y = (h * s.broadcast_cols_like(h)) * w.broadcast_rows_like(h);
    let z = h + y;
    (y, z)
}

#[function(outputs(h))]
fn add_2d(x: Value<Real, 2>, r: Value<Real, 2>) -> Value<Real, 2> {
    x + r
}

#[function(outputs(s))]
fn rms_scale_2d(h: Value<Real, 2>, eps: Value<Real, 0>) -> Value<Real, 2> {
    let ms = (h * h).row_mean();
    (ms + eps.broadcast_like(ms)).rsqrt()
}

#[function(outputs(y))]
fn scale_mul_2d(h: Value<Real, 2>, s: Value<Real, 2>, w: Value<Real, 2>) -> Value<Real, 2> {
    (h * s.broadcast_cols_like(h)) * w.broadcast_rows_like(h)
}

#[function(outputs(h, s))]
fn stage1_h_s(
    x: Value<Real, 2>,
    r: Value<Real, 2>,
    eps: Value<Real, 0>,
) -> (Value<Real, 2>, Value<Real, 2>) {
    let h = x + r;
    let ms = (h * h).row_mean();
    let s = (ms + eps.broadcast_like(ms)).rsqrt();
    (h, s)
}

#[function(outputs(y, z))]
fn stage2_y_z(
    h: Value<Real, 2>,
    s: Value<Real, 2>,
    w: Value<Real, 2>,
) -> (Value<Real, 2>, Value<Real, 2>) {
    let y = (h * s.broadcast_cols_like(h)) * w.broadcast_rows_like(h);
    let z = h + y;
    (y, z)
}

#[test]
fn rmsnorm_residual_single_reference_projects_three_realizations_and_exact_liveness() {
    let rows = 4;
    let width = 8;
    let unit = verimath::CoreValueRange {
        lo: CoreDy { m: -1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let eps_range = verimath::CoreValueRange {
        lo: CoreDy { m: 1, e: 0 },
        hi: CoreDy { m: 1, e: 0 },
    };
    let ref_tol = TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e: -10 },
        rel_tol: CoreDy { m: 1, e: -10 },
        scale: ToleranceScale::Exact,
    };
    let reference = rmsnorm_residual::freeze(
        rmsnorm_residual::Tensors {
            x: Tensor::f32([rows, width]).range(unit),
            r: Tensor::f32([rows, width]).range(unit),
            w: Tensor::f32([1, width]).range(unit),
            eps: Tensor::f32([]).range(eps_range),
            y: Tensor::f32([rows, width]),
            z: Tensor::f32([rows, width]),
        },
        Contract::algebraic(ref_tol),
    )
    .unwrap();

    // Locate `h`, `s`, `y`, `z` directly inside the untouched reference DAG.
    let (h_id, s_id, y_id, z_id) = reference
        .with(|op| {
            let m = op.math();
            let nodes = &reference.data().math.nodes;
            let z_id = m.z.id();
            let y_id = m.y.id();
            let (h_id, y_check) = binary(nodes, z_id, BinaryOp::Add);
            assert_eq!(y_check, y_id);
            let (hs_id, _) = binary(nodes, y_id, BinaryOp::Mul);
            let (h_check, s_id) = binary(nodes, hs_id, BinaryOp::Mul);
            assert_eq!(h_check, h_id);
            (h_id, s_id, y_id, z_id)
        })
        .unwrap();

    // Liveness check 1: re-cut after `s` requires BOTH `h[rows, width]` and `s[rows, 1]` as live-outs.
    let mut stage1_cut = reference.cut_builder();
    stage1_cut.include_subgraph(&[h_id, s_id]).unwrap();
    let stage1_live = stage1_cut.required_live_outs();
    assert!(stage1_live.contains(&h_id));
    assert!(stage1_live.contains(&s_id));
    assert!(!stage1_live.contains(&y_id));

    // Liveness check 2: fusing up to `y` while leaving `z` outside REQUIRES `h` as a live-out.
    let mut y_only_cut = reference.cut_builder();
    y_only_cut.include_subgraph(&[y_id]).unwrap();
    let y_only_live = y_only_cut.required_live_outs();
    assert!(y_only_live.contains(&y_id));
    assert!(y_only_live.contains(&h_id));

    // Liveness check 3: fusing `y` and `z` together keeps `h` and `s` completely internal!
    let mut full_cut = reference.cut_builder();
    full_cut.include_subgraph(&[y_id, z_id]).unwrap();
    let full_live = full_cut.required_live_outs();
    assert_eq!(full_live, vec![y_id, z_id]);
    assert!(!full_live.contains(&h_id));
    assert!(!full_live.contains(&s_id));

    let k_contract = Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e: -20 },
        rel_tol: CoreDy { m: 1, e: -20 },
        scale: ToleranceScale::Exact,
    });

    // Realization 1: 4 separate unfused kernels against the untouched reference.
    let g_unfused = reference
        .with(|op| {
            let p = op.ports();
            let mut gb = reference.graph_builder();
            let sx = gb.slot_for_port(p.x).unwrap();
            let sr = gb.slot_for_port(p.r).unwrap();
            let sw = gb.slot_for_port(p.w).unwrap();
            let sy = gb.slot_for_port(p.y).unwrap();
            let sz = gb.slot_for_port(p.z).unwrap();
            let sh = gb.intermediate(Storage::F32, &[rows, width], None).unwrap();
            let ss = gb.intermediate(Storage::F32, &[rows, 1], None).unwrap();
            let k_add = add_2d::freeze(
                add_2d::Tensors {
                    x: Tensor::f32([rows, width]),
                    r: Tensor::f32([rows, width]),
                    h: Tensor::f32([rows, width]),
                },
                k_contract,
            )
            .unwrap();
            let k_rms = rms_scale_2d::freeze(
                rms_scale_2d::Tensors {
                    h: Tensor::f32([rows, width]),
                    eps: Tensor::f32([]).range(eps_range),
                    s: Tensor::f32([rows, 1]),
                },
                k_contract,
            )
            .unwrap();
            let k_mul = scale_mul_2d::freeze(
                scale_mul_2d::Tensors {
                    h: Tensor::f32([rows, width]),
                    s: Tensor::f32([rows, 1]),
                    w: Tensor::f32([1, width]),
                    y: Tensor::f32([rows, width]),
                },
                k_contract,
            )
            .unwrap();
            let k_res = add_2d::freeze(
                add_2d::Tensors {
                    x: Tensor::f32([rows, width]),
                    r: Tensor::f32([rows, width]),
                    h: Tensor::f32([rows, width]),
                },
                k_contract,
            )
            .unwrap();
            gb.call_frozen(k_add, vec![], vec![], &[sx, sr, sh])
                .unwrap()
                .call_frozen(k_rms, vec![], vec![0], &[sh, ss])
                .unwrap()
                .call_frozen(k_mul, vec![], vec![], &[sh, ss, sw, sy])
                .unwrap()
                .call_frozen(k_res, vec![], vec![], &[sh, sy, sz])
                .unwrap();
            gb.build()
        })
        .unwrap();
    assert_eq!(g_unfused.calls.len(), 4);
    assert_eq!(g_unfused.slots.len(), 7);

    // Realization 2: fully fused single kernel.
    let g_fused = reference
        .with(|op| {
            let p = op.ports();
            let mut gb = reference.graph_builder();
            let sx = gb.slot_for_port(p.x).unwrap();
            let sr = gb.slot_for_port(p.r).unwrap();
            let sw = gb.slot_for_port(p.w).unwrap();
            let sy = gb.slot_for_port(p.y).unwrap();
            let sz = gb.slot_for_port(p.z).unwrap();
            let k_fused = rmsnorm_residual::freeze(
                rmsnorm_residual::Tensors {
                    x: Tensor::f32([rows, width]).range(unit),
                    r: Tensor::f32([rows, width]).range(unit),
                    w: Tensor::f32([1, width]).range(unit),
                    eps: Tensor::f32([]).range(eps_range),
                    y: Tensor::f32([rows, width]),
                    z: Tensor::f32([rows, width]),
                },
                k_contract,
            )
            .unwrap();
            gb.call_frozen(k_fused, vec![], vec![0], &[sx, sr, sw, sy, sz])
                .unwrap();
            gb.build()
        })
        .unwrap();
    assert_eq!(g_fused.calls.len(), 1);
    assert_eq!(g_fused.slots.len(), 5);

    // Realization 3: re-cut after `s`, passing `h[rows, width]` (F32 or BF16) and `s[rows, 1]`.
    for h_storage in [Storage::F32, Storage::Bf16] {
        let g_recut = reference
            .with(|op| {
                let p = op.ports();
                let mut gb = reference.graph_builder();
                let sx = gb.slot_for_port(p.x).unwrap();
                let sr = gb.slot_for_port(p.r).unwrap();
                let sw = gb.slot_for_port(p.w).unwrap();
                let sy = gb.slot_for_port(p.y).unwrap();
                let sz = gb.slot_for_port(p.z).unwrap();
                let sh = gb.intermediate(h_storage, &[rows, width], None).unwrap();
                let ss = gb.intermediate(Storage::F32, &[rows, 1], None).unwrap();
                let k1 = stage1_h_s::freeze(
                    stage1_h_s::Tensors {
                        x: Tensor::f32([rows, width]),
                        r: Tensor::f32([rows, width]),
                        eps: Tensor::f32([]).range(eps_range),
                        h: Tensor::new(h_storage, [rows, width]),
                        s: Tensor::f32([rows, 1]),
                    },
                    k_contract,
                )
                .unwrap();
                let k2 = stage2_y_z::freeze(
                    stage2_y_z::Tensors {
                        h: Tensor::new(h_storage, [rows, width]),
                        s: Tensor::f32([rows, 1]),
                        w: Tensor::f32([1, width]),
                        y: Tensor::f32([rows, width]),
                        z: Tensor::f32([rows, width]),
                    },
                    k_contract,
                )
                .unwrap();
                gb.call_frozen(k1, vec![], vec![0], &[sx, sr, sh, ss])
                    .unwrap()
                    .call_frozen(k2, vec![], vec![], &[sh, ss, sw, sy, sz])
                    .unwrap();
                gb.build()
            })
            .unwrap();
        assert_eq!(g_recut.calls.len(), 2);
        assert_eq!(g_recut.slots[5].dtype, h_storage);
    }
}

#[function(outputs(y, next_a = state_a, next_b = state_b))]
fn two_state_step(
    x: Value<Real, 1>,
    state_a: Value<Real, 1>,
    state_b: Value<Real, 1>,
) -> (Value<Real, 1>, Value<Real, 1>, Value<Real, 1>) {
    let next_a = x + state_a;
    let next_b = state_b + state_b;
    (next_a, next_a, next_b)
}

#[test]
fn graph_builder_records_persistent_state_transitions_and_allows_explicit_miswire_control() {
    let v = Tensor::f32([4]);
    let reference = two_state_step::freeze(
        two_state_step::Tensors {
            x: v,
            state_a: v.protect_first(),
            state_b: v,
            y: v,
        },
        Contract::algebraic(tolerance()),
    )
    .unwrap();
    let (ok_graph, bad_graph) = reference
        .with(|op| {
            let p = op.ports();
            let gb_ok = reference.graph_builder();
            let sb = gb_ok.slot_for_port(p.state_b).unwrap();
            let g_ok = gb_ok.build();
            let mut gb_bad = reference.graph_builder();
            gb_bad.set_state_write_slot(1, sb).unwrap();
            (g_ok, gb_bad.build())
        })
        .unwrap();
    assert_eq!(ok_graph.states.len(), 2);
    assert_eq!(ok_graph.states[0].ref_state_buf, 1);
    assert_eq!(ok_graph.states[0].read_slot, 1);
    assert_eq!(ok_graph.states[0].write_slot, 1);
    assert!(ok_graph.states[0].null_slot_protected);
    assert_eq!(ok_graph.states[1].ref_state_buf, 2);
    assert!(!ok_graph.states[1].null_slot_protected);
    assert_eq!(bad_graph.states[0].write_slot, 2);
}

#[function(outputs(c), buffers(c, b, a))]
fn batched_contraction_sym_k(
    a: Value<Real, 3>,
    b: Value<Real, 3>,
    k_dim: Value<Int, 0>,
) -> Value<Real, 3> {
    let _ = k_dim;
    let dom = a.domain([a.axis(0), a.axis(1), b.axis(1)]);
    let (bi, mi, ni) = (dom.coord(0), dom.coord(1), dom.coord(2));
    let k_len = a.extent(2, dom);
    dom.sum_over(k_len, |k| a.gather([bi, mi, k]) * b.gather([bi, ni, k]))
        * dom.dyadic(CoreDy { m: 1, e: -2 })
}

#[function(outputs(o), buffers(o, v, q, k))]
fn four_d_sliding_window_gqa(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
    s_dim: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = s_dim;
    let dom = q.domain(q.axes());
    let (b, h, i, c) = (dom.coord(0), dom.coord(1), dom.coord(2), dom.coord(3));
    let pg = q.const_axis(1).unwrap() / k.const_axis(1).unwrap();
    let g = h.floor_div(dom.int(pg as i64));
    let seq = q.extent(2, dom);
    let d_len = dom.int(128);
    let scale = d_len.real().sqrt();
    let zero = dom.zero();
    dom.weighted_mean(seq, |j| {
        let dot = zero.fold_to(d_len, |d, acc| {
            acc + q.gather([b, h, i, d]) * k.gather([b, g, j, d])
        });
        let ex = (dot / scale).exp();
        let masked = j.greater(i).or((i - j).greater_eq(dom.int(32)));
        (masked.select(zero, ex), v.gather([b, g, j, c]))
    })
}

#[function(outputs(out, next_state = state))]
fn sym_3d_row_max_and_inout(
    x: Value<Real, 3>,
    state: Value<Real, 3>,
) -> (Value<Real, 3>, Value<Real, 3>) {
    let peak = x.reduce_max_axis(2).broadcast_axis_like(2, x);
    let centered = x - peak;
    let next = state + centered;
    (centered, next)
}

#[test]
fn native_nd_symbolic_dim_contraction_gqa_and_inout_freeze_cleanly() {
    use verimath::{Axis, Dim};
    use verimath_model::opspec::Extent;

    let k_dim = Dim::new(0, 64, 256, 64);
    let mm = batched_contraction_sym_k::freeze(
        batched_contraction_sym_k::Tensors {
            a: Tensor::bf16_axes([Axis::Const(4), Axis::Const(128), Axis::Sym(k_dim)]),
            b: Tensor::bf16_axes([Axis::Const(4), Axis::Const(64), Axis::Sym(k_dim)]),
            k_dim: Tensor::dim_u32(k_dim),
            c: Tensor::bf16([4, 128, 64]),
        },
        Contract::algebraic(tolerance()),
    )
    .unwrap();
    let s = mm.data();
    assert_eq!(s.domain.dims.len(), 1);
    assert_eq!(s.domain.dims[0], k_dim.bound());
    assert_eq!(s.domain.scalars.len(), 1);
    assert_eq!(s.domain.scalars[0].binds_dim, Some(0));
    assert_eq!(s.effects.access, [Access::Out, Access::In, Access::In]);
    assert_eq!(s.math.outputs[0].target, 0);
    assert!(matches!(
        s.domain.buffers[2].shape.as_slice(),
        [
            Extent::Const { val: 4 },
            Extent::Const { val: 128 },
            Extent::Dim { dim_id: 0 }
        ]
    ));
    mm.with(|op| {
        assert_eq!(op.ports().c.location(), Location::Buffer(0));
        assert_eq!(op.ports().b.location(), Location::Buffer(1));
        assert_eq!(op.ports().a.location(), Location::Buffer(2));
        assert_eq!(op.ports().k_dim.location(), Location::Scalar(0));
    })
    .unwrap();

    let seq_dim = Dim::bounded(0, 64, 512);
    let gqa = four_d_sliding_window_gqa::freeze(
        four_d_sliding_window_gqa::Tensors {
            q: Tensor::bf16([2, 8, 1, 128]).with_dim(2, seq_dim),
            k: Tensor::bf16([2, 2, 1, 128]).with_dim(2, seq_dim),
            v: Tensor::bf16([2, 2, 1, 128]).with_dim(2, seq_dim),
            s_dim: Tensor::dim_u32(seq_dim),
            o: Tensor::f32([2, 8, 1, 128]).with_dim(2, seq_dim),
        },
        Contract::algebraic(tolerance()),
    )
    .unwrap();
    let gs = gqa.data();
    assert_eq!(gs.domain.dims.len(), 1);
    assert_eq!(gs.domain.scalars[0].binds_dim, Some(0));
    assert_eq!(
        gs.effects.access,
        [Access::Out, Access::In, Access::In, Access::In]
    );
    gqa.with(|op| {
        assert_eq!(op.ports().o.location(), Location::Buffer(0));
        assert_eq!(op.ports().v.location(), Location::Buffer(1));
        assert_eq!(op.ports().q.location(), Location::Buffer(2));
        assert_eq!(op.ports().k.location(), Location::Buffer(3));
    })
    .unwrap();

    let rows_dim = Dim::new(0, 16, 1024, 16);
    let t3 = Tensor::f32([2, 1, 64]).with_dim(1, rows_dim);
    let st = sym_3d_row_max_and_inout::freeze(
        sym_3d_row_max_and_inout::Tensors {
            x: t3,
            state: t3.protect_first(),
            out: t3,
        },
        Contract::algebraic(tolerance()),
    )
    .unwrap();
    assert_eq!(
        st.data().effects.access,
        [Access::In, Access::InOut, Access::Out]
    );
    assert_eq!(st.data().effects.null_slot_protected, [false, true, false]);
    assert!(st.data().math.nodes.iter().any(|n| matches!(
        n,
        Expr::Reduce {
            kind: ReduceKind::Max,
            ..
        }
    )));

    // Conflicting symbolic bounds for the same dim_id are rejected.
    let bad_dim = Dim::new(0, 32, 256, 32);
    assert_eq!(
        batched_contraction_sym_k::freeze(
            batched_contraction_sym_k::Tensors {
                a: Tensor::bf16_axes([Axis::Const(4), Axis::Const(128), Axis::Sym(k_dim)]),
                b: Tensor::bf16_axes([Axis::Const(4), Axis::Const(64), Axis::Sym(bad_dim)]),
                k_dim: Tensor::dim_u32(k_dim),
                c: Tensor::bf16([4, 128, 64]),
            },
            Contract::algebraic(tolerance()),
        )
        .err(),
        Some(Error::InvalidDim { dim_id: 0 })
    );
}
