//! Two disjoint, equally sized, contiguous K partitions.
//! Each [rows, 2, K/2] view shares the original dense [rows, K] byte order.
use super::tile::{self, Fault};
use super::{contract, symmetric};
use verikernel_format::{freeze_spec, read_spec};
use verimath::{Axis, Dim, Int, Real, Tensor, Value, function};
use verimath_model::graph::{CallBinding, CallCut, GraphSpec, SlotDecl, SlotKind};
use verimath_model::opspec::{Extent, OpSpec};

#[function(outputs(partial))]
fn partitions(a: Value<Real, 3>, b: Value<Real, 3>, rows: Value<Int, 0>) -> Value<Real, 3> {
    let _ = rows;
    let d = a.domain([a.axis(1), a.axis(0), b.axis(0)]);
    let (s, i, j) = (d.coord(0), d.coord(1), d.coord(2));
    d.sum_over(a.extent(2, d), |k| {
        a.gather([i, s, k]) * b.gather([j, s, k])
    })
}

#[function(outputs(c))]
fn combine(partial: Value<Real, 3>, rows: Value<Int, 0>) -> Value<Real, 2> {
    let _ = rows;
    let d = partial.domain([partial.axis(1), partial.axis(2)]);
    let (i, j) = (d.coord(0), d.coord(1));
    partial.gather([d.int(0), i, j]) + partial.gather([d.int(1), i, j])
}

#[function(outputs(c))]
fn projection(a: Value<Real, 3>, b: Value<Real, 3>, rows: Value<Int, 0>) -> Value<Real, 2> {
    let _ = rows;
    let d = a.domain([a.axis(0), b.axis(0)]);
    let (i, j) = (d.coord(0), d.coord(1));
    let dot = |s| {
        d.sum_over(a.extent(2, d), |k| {
            a.gather([i, s, k]) * b.gather([j, s, k])
        })
    };
    dot(d.int(0)) + dot(d.int(1))
}

pub(super) fn slot(spec: &OpSpec, id: usize, kind: SlotKind) -> SlotDecl {
    let b = &spec.domain.buffers[id];
    SlotDecl {
        kind,
        dtype: b.dtype,
        value_range: b.value_range,
        shape: b
            .shape
            .iter()
            .map(|e| match *e {
                Extent::Const { val } => Extent::Const { val },
                Extent::Dim { dim_id } => Extent::Dim { dim_id },
                _ => panic!("expected a dense tensor"),
            })
            .collect(),
    }
}

pub(super) fn call(spec: &OpSpec, buffers: Vec<u32>) -> CallCut {
    CallCut {
        spec: read_spec(&freeze_spec(spec).unwrap()).unwrap(),
        binding: CallBinding {
            dims: vec![0],
            scalars: vec![0],
            buffers,
        },
    }
}

fn split(arch: verikernel::TargetArch, cols: u32, width: u32, negative: bool) {
    use super::package::{Output, checked, rejected, validate};
    use verikernel_check::verify_certified_graph;
    use verikernel_cli::package_checked_graph;
    assert!(width.is_multiple_of(2));
    let half = width / 2;
    let rounded = half.next_multiple_of(16);
    let m = Dim::bounded(0, 1, 32);
    let (n, k) = (Axis::Const(cols.into()), Axis::Const(half.into()));
    let splits = Axis::Const(2);
    let rows = Tensor::dim_u32(m);
    let a = Tensor::bf16_axes([Axis::Sym(m), splits, k]).range(symmetric(-6));
    let b = Tensor::bf16_axes([n, splits, k]).range(symmetric(-6));
    let c = Tensor::f32_axes([Axis::Sym(m), n]);
    let partial = Tensor::f32_axes([splits, Axis::Sym(m), n]);
    let reference = projection::freeze(
        projection::Tensors { a, b, rows, c },
        contract(2 * i128::from(rounded) + 2, -18),
    )
    .unwrap();
    let dots = partitions::freeze(
        partitions::Tensors {
            a,
            b,
            rows,
            partial,
        },
        contract(rounded.into(), -18),
    )
    .unwrap();
    let reduction = combine::freeze(
        combine::Tensors {
            partial: partial.range(symmetric(6)),
            rows,
            c,
        },
        contract(1, -17),
    )
    .unwrap();
    let r = reference.data();
    let g = GraphSpec {
        slots: vec![
            slot(r, 0, SlotKind::ExternalIn { ref_buf: 0 }),
            slot(r, 1, SlotKind::ExternalIn { ref_buf: 1 }),
            slot(r, 2, SlotKind::ExternalOut { ref_buf: 2 }),
            slot(dots.data(), 2, SlotKind::Intermediate),
        ],
        states: vec![],
        calls: vec![
            call(dots.data(), vec![0, 1, 3]),
            call(reduction.data(), vec![3, 2]),
        ],
    };
    let first = |fault| {
        verikernel::build(
            &dots,
            tile::launch("partial_dot", arch, cols, 2, 1),
            |k, op| {
                let p = *op.ports();
                tile::emit(
                    k,
                    tile::Dot {
                        a: p.a,
                        b: p.b,
                        c: p.partial,
                        m: p.rows,
                        reference: op.math().partial,
                    },
                    cols,
                    half,
                    1,
                    fault,
                )
            },
        )
        .unwrap()
    };
    let sub = first(Fault::None);
    let second = |fault| {
        verikernel::build(
            &reduction,
            tile::launch("sum_pairs", arch, cols, 1, 1),
            |k, op| {
                let p = *op.ports();
                tile::reduce(k, p.partial, p.c, p.rows, op.math().c, cols, fault)
            },
        )
        .unwrap()
    };
    let sub2 = second(Fault::None);
    let frame = freeze_spec(r).unwrap();
    if negative {
        rejected(&sub, &first(Fault::Stride));
        rejected(&sub2, &second(Fault::Sum));
        assert!(verify_certified_graph(&frame, &g, vec![checked(&sub2), checked(&sub)]).is_err());
        return;
    }
    let graph = verify_certified_graph(&frame, &g, vec![checked(&sub), checked(&sub2)])
        .expect("split contraction graph");
    let original = graph
        .general_binding()
        .expect("ordinary contraction binder");
    assert_eq!(original.emit_call(0), graph.emit_call(0));
    assert_eq!(original.emit_call(1), graph.emit_call(1));
    assert_eq!(graph.emit_call(0).unwrap(), sub.ptx_bytes().unwrap());
    assert_eq!(graph.emit_call(1).unwrap(), sub2.ptx_bytes().unwrap());
    let out = Output::new(arch, "split_contraction", &frame);
    let names = ["partial_dot", "sum_pairs"];
    let package =
        package_checked_graph(&graph, &names.map(|name| out.spec(name))).expect("package graph");
    assert_eq!(package.call_count, 2);
    assert_eq!(package.slot_count, 4);
    assert_eq!(package.verified_outputs, vec![2]);
    out.replay(&frame, &g, [&sub, &sub2], &package);
    for ((artifact, name), planes) in package.artifacts.into_iter().zip(names).zip([2, 1]) {
        assert_eq!(artifact.graph_calls, Some(2));
        let candidate = validate(artifact, name, arch);
        super::package::row_tiles(&candidate, cols, planes, 32);
    }
}

#[test]
fn split_contraction_graph() {
    for arch in super::package::TARGETS {
        for n in super::dense::SHAPES {
            for k in super::dense::SHAPES {
                split(arch, n, k, false);
            }
        }
    }
}

#[test]
fn both_partitions_end_inside_a_tile() {
    for arch in super::package::TARGETS {
        split(arch, 4096, 2 * 1031, false);
    }
}

#[test]
fn duplicate_partial_and_swapped_kernels() {
    for arch in super::package::TARGETS {
        split(arch, 4096, 1024, true);
    }
}
