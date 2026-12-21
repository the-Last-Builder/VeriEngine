//! Four independent rows per CTA, with one full warp per contiguous stripe.
use super::*;

#[function(outputs(out))]
fn table_gather(
    table: Value<Real, 2>,
    indices: Value<Int, 1>,
    rows: Value<Int, 0>,
) -> Value<Real, 2> {
    let _ = rows;
    let d = table.domain([indices.axis(0), table.axis(1)]);
    table.gather([indices.gather([d.coord(0)]), d.coord(1)])
}

#[derive(Clone, Copy, PartialEq)]
enum Guard {
    Complete,
    Missing,
    Late,
}

fn gather(target: TargetArch, upper: Option<i128>, guard: Guard) -> Submission {
    let indices = Tensor::new(Storage::U32, [1]).with_dim(0, ROWS);
    let op = table_gather::freeze(
        table_gather::Tensors {
            table: Tensor::bf16([151936, 4096]),
            indices: upper.map_or(indices, |n| indices.range(range(0, n))),
            rows: Tensor::dim_u32(ROWS),
            out: Tensor::bf16([1, 4096]).with_dim(0, ROWS),
        },
        contract(ZERO, ZERO),
    )
    .unwrap();
    let grid = [
        DimExpr::Const { val: 128 },
        DimExpr::CdivConst {
            dim_id: 0,
            divisor: 4,
        },
        ONE,
    ];
    let launch = LaunchConfig::new("table_gather", target, grid, [32, 4, 1]);
    build(&op, launch, |k, op| {
        let p = op.ports();
        let (a, b, c) = (k.rd()?, k.rd()?, k.rd()?);
        let table = k.ld_param_u64(a, p.table)?;
        let indices = k.ld_param_u64(b, p.indices)?;
        let out = k.ld_param_u64(c, p.out)?;
        let (n, x, y, i, j) = (k.r()?, k.r()?, k.r()?, k.r()?, k.r()?);
        let n = k.ld_param_u32(n, p.rows)?;
        let x = k.read_special(x, SpecialReg::CtaIdX)?;
        let y = k.read_special(y, SpecialReg::CtaIdY)?;
        let i = k.read_special(i, SpecialReg::TidX)?;
        let j = k.read_special(j, SpecialReg::TidY)?;
        let col = k.mad_lo_u32(i.reg(), x, 32, i)?;
        let row = k.mad_lo_u32(j.reg(), y, 4, j)?;
        let active = k.pred()?;
        let active = k.setp_u32(active, CmpOp::Lt, row, n)?;
        fn read_index<'k>(
            k: &mut Kernel<'k>,
            indices: Def<'k, Reg64>,
            row: Def<'k, Reg32>,
        ) -> Result<Def<'k, Reg32>> {
            let idx = address(k, indices, row, 4)?;
            let r = k.r()?;
            k.ld_global_u32(r, idx)
        }
        fn copy<'k>(
            k: &mut Kernel<'k>,
            table: Def<'k, Reg64>,
            indices: Def<'k, Reg64>,
            out: Def<'k, Reg64>,
            row: Def<'k, Reg32>,
            col: Def<'k, Reg32>,
            early: Option<Def<'k, Reg32>>,
        ) -> Result<()> {
            let id = match early {
                Some(value) => value,
                None => read_index(k, indices, row)?,
            };
            let r = id.reg();
            let src = k.mad_lo_u32(r, id, 4096, col)?;
            let src = address(k, table, src, 2)?;
            let f = k.f32()?;
            let value = k.ld_global_bf16_to_f32(f, src)?;
            let dst = k.mad_lo_u32(r, row, 4096, col)?;
            let dst = address(k, out, dst, 2)?;
            k.st_global_f32_as_bf16(dst, value)
        }
        if guard == Guard::Missing {
            copy(k, table, indices, out, row, col, None)
        } else {
            let early = if guard == Guard::Late {
                Some(read_index(k, indices, row)?)
            } else {
                None
            };
            k.if_then(active, |k| copy(k, table, indices, out, row, col, early))
        }
    })
    .unwrap()
}

#[test]
fn guarded_indirect_gather() {
    for target in TARGETS {
        package(
            target,
            gather(target, Some(151935), Guard::Complete),
            &[
                "setp.lt.u32",
                "@!%p0 bra",
                "ld.global.u32",
                "ld.global.b16",
                "st.global.b16",
            ],
        );
    }
}

#[test]
fn rejects_missing_or_out_of_bounds_indices() {
    for target in TARGETS {
        let reference = gather(target, Some(151935), Guard::Complete);
        for bound in [None, Some(151936)] {
            reject_contract(&reference, gather(target, bound, Guard::Complete));
        }
    }
}

#[test]
fn rejects_unprotected_tail() {
    for target in TARGETS {
        let reference = gather(target, Some(151935), Guard::Complete);
        reject_program(&reference, gather(target, Some(151935), Guard::Missing));
    }
}

#[test]
fn rejects_index_read_before_guard() {
    for target in TARGETS {
        let reference = gather(target, Some(151935), Guard::Complete);
        let twin = gather(target, Some(151935), Guard::Late);
        let bytes = twin.ptx_bytes().unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.find("ld.global.u32").unwrap() < text.find("@!%p0 bra").unwrap());
        reject_program(&reference, twin);
    }
}

// The public tensor builder records value ranges. The canonical contract
// frame can also declare pairwise uniqueness independently of that range.
#[test]
fn uniqueness_does_not_replace_a_range() {
    use verimath_model::opspec::Uniqueness::{Unique, UniqueExcept};
    for target in TARGETS {
        let reference = gather(target, Some(151935), Guard::Complete);
        let checked = certified(&reference);
        let (s, p, l) = checked.frames();
        let mut spec = verikernel_format::read_spec(s).unwrap();
        for (inv, hi) in [(Unique, 151935), (UniqueExcept(0), 0)] {
            spec.domain.buffers[1].elem_invariant = Some(inv);
            spec.domain.buffers[1].value_range = Some(range(0, hi));
            let bounded = verikernel_format::freeze_spec(&spec).unwrap();
            let Verdict::Pass(result) = verify(&bounded, p, l, None).verdict else {
                panic!("bounded {inv:?} input was refused");
            };
            assert_eq!(result.frames(), (bounded.as_slice(), p, l));
            assert_eq!(result.emit(), checked.emit());
            spec.domain.buffers[1].value_range = None;
            let unbounded = verikernel_format::freeze_spec(&spec).unwrap();
            rejected(&unbounded, p, l);
        }
    }
}

#[test]
fn rejects_grid_that_omits_tail_rows() {
    for target in TARGETS {
        let reference = gather(target, Some(151935), Guard::Complete);
        let checked = certified(&reference);
        let (s, p, l) = checked.frames();
        let mut launch = verikernel_format::read_launch(l).unwrap();
        launch.grid[1] = DimExpr::CdivConst {
            dim_id: 0,
            divisor: 8,
        };
        let other = verikernel_format::freeze_launch(&launch).unwrap();
        assert_ne!(l, other);
        let program = verikernel_format::read_program(p).unwrap();
        let (_, ptx) = verikernel_format::emit::lower_and_encode_ptx(&launch, &program).unwrap();
        assert_eq!(ptx, checked.emit());
        rejected(s, p, &other);
    }
}
