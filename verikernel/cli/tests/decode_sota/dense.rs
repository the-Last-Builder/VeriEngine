//! A symbolic launch covers every row count through the declared maximum.
use super::package::{TARGETS, assemble, rejected, row_tiles};
use super::tile::{Dot, Fault, emit, launch};
use super::{contract, symmetric};
use verikernel::{Submission, TargetArch, build};
use verimath::{Axis, Dim, Int, Real, Tensor, Value, function};

pub const SHAPES: [u32; 4] = [1024, 4096, 12288, 151936];

#[function(outputs(c))]
fn matmul(a: Value<Real, 2>, b: Value<Real, 2>, rows: Value<Int, 0>) -> Value<Real, 2> {
    let _ = rows;
    let d = a.domain([a.axis(0), b.axis(0)]);
    let (i, j) = (d.coord(0), d.coord(1));
    d.sum_over(a.extent(1, d), |k| a.gather([i, k]) * b.gather([j, k]))
}

fn matrix(arch: TargetArch, max_m: u64, n: u32, width: u32, fault: Fault) -> Submission {
    let m = Dim::bounded(0, 1, max_m);
    let (cols, k) = (Axis::Const(n.into()), Axis::Const(width.into()));
    let a = Tensor::bf16_axes([Axis::Sym(m), k]).range(symmetric(-6));
    let b = Tensor::bf16_axes([cols, k]).range(symmetric(-6));
    let c = Tensor::f32_axes([Axis::Sym(m), cols]);
    let op = matmul::freeze(
        matmul::Tensors {
            a,
            b,
            rows: Tensor::dim_u32(m),
            c,
        },
        contract(width.next_multiple_of(16).into(), -18),
    )
    .unwrap();
    let height = if max_m <= 32 { 1 } else { 4 };
    build(&op, launch("row_dot", arch, n, 1, height), |k, op| {
        let p = *op.ports();
        emit(
            k,
            Dot {
                a: p.a,
                b: p.b,
                c: p.c,
                m: p.rows,
                reference: op.math().c,
            },
            n,
            width,
            height,
            fault,
        )
    })
    .unwrap()
}

#[test]
fn guarded_row_and_inner_tails() {
    for arch in TARGETS {
        let sub = matrix(arch, 257, 4096, 1031, Fault::None);
        let bytes = sub.ptx_bytes().unwrap();
        let ptx = std::str::from_utf8(&bytes).unwrap();
        assert_eq!(ptx.matches("@!%p0 bra").count(), 2);
        assert!(ptx.contains("@!%p2 bra"));
        let candidate = assemble(&sub, "row_dot", arch);
        row_tiles(&candidate, 4096, 1, 257);
    }
}

#[test]
fn unguarded_store_one_past_end_load_and_nonzero_padding() {
    for arch in TARGETS {
        let control = matrix(arch, 257, 4096, 1031, Fault::None);
        for fault in [
            Fault::Store,
            Fault::RowLoad,
            Fault::Load,
            Fault::Padding,
            Fault::RowStride,
        ] {
            rejected(&control, &matrix(arch, 257, 4096, 1031, fault));
        }
    }
}

#[test]
fn single_to_thirty_two_rows() {
    for arch in TARGETS {
        let skinny = matrix(arch, 32, 1024, 1024, Fault::None);
        rejected(&skinny, &matrix(arch, 32, 1024, 1024, Fault::RowStride));
        for n in SHAPES {
            for k in SHAPES {
                let sub = matrix(arch, 32, n, k, Fault::None);
                let candidate = assemble(&sub, "row_dot", arch);
                row_tiles(&candidate, n, 1, 32);
            }
        }
    }
}

#[test]
fn tile_and_rounding_bounds() {
    use verikernel::DimExpr;
    use verikernel_check::{Verdict, verify};
    use verikernel_format::{freeze_launch, freeze_spec, read_launch, read_spec};
    for arch in TARGETS {
        let original = matrix(arch, 257, 4096, 1031, Fault::None);
        super::package::checked(&original);
        let (s, p, l) = original.frames();
        let reject = |spec: &[u8], launch: &[u8]| {
            for hints in [None, Some(&original.hints())] {
                assert!(matches!(
                    verify(spec, p, launch, hints).verdict,
                    Verdict::Inconclusive(_) | Verdict::Fail(_)
                ));
            }
        };
        for id in [0, 1] {
            let mut spec = read_spec(s).unwrap();
            spec.domain.buffers[id].value_range = Some(symmetric(-5));
            reject(&freeze_spec(&spec).unwrap(), l);
        }
        let mut spec = read_spec(s).unwrap();
        // A budget for the logical width omits the final padded iterations.
        spec.numerics.output_tolerance[2] = Some(contract(1031, -18).default_tolerance);
        reject(&freeze_spec(&spec).unwrap(), l);
        for cols in [127, 129] {
            let mut launch = read_launch(l).unwrap();
            launch.grid[0] = DimExpr::Const { val: cols };
            reject(s, &freeze_launch(&launch).unwrap());
        }
        let mut launch = read_launch(l).unwrap();
        launch.grid[1] = DimExpr::CdivConst {
            dim_id: 0,
            divisor: 5,
        };
        reject(s, &freeze_launch(&launch).unwrap());
    }
}

#[test]
fn shortest_and_widest_padded_rows() {
    for arch in TARGETS {
        for (rows, n, k) in [(1, 32, 1), (4096, 155648, 155647)] {
            let sub = matrix(arch, rows, n, k, Fault::None);
            let bytes = sub.ptx_bytes().unwrap();
            let ptx = std::str::from_utf8(&bytes).unwrap();
            assert!(ptx.contains("mul.wide.u32"));
            assert!(ptx.contains(&format!("mov.u32 %r12, {};", k.next_multiple_of(16))));
            let candidate = assemble(&sub, "row_dot", arch);
            row_tiles(&candidate, n, 1, rows);
        }
    }
}
