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
