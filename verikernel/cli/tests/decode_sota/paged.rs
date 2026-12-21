//! Decode through prefill over 16-token pages. The physical pool can hold
//! two full sequences. Entries may alias, repeat or reorder any block.
use super::attention::{attention, normalize, pieces};
use super::pages::{self, Fault, Inputs, config};
use super::rescale::{self, Merge};
use super::{contract, symmetric};
use verikernel::{Submission, TargetArch, build};
use verimath::{CoreDy, CoreValueRange, Dim, Int, Real, Storage, Tensor};

const ROWS: Dim = Dim::bounded(0, 1, 128);

fn bounds(lo: i128, hi: i128) -> CoreValueRange {
    CoreValueRange {
        lo: CoreDy { m: lo, e: 0 },
        hi: CoreDy { m: hi, e: 0 },
    }
}

fn q(rows: Dim, e: i64) -> Tensor<Real, 4> {
    Tensor::bf16([2, 4, 1, 128])
        .with_dim(2, rows)
        .range(symmetric(e))
}
fn kv(e: i64) -> Tensor<Real, 4> {
    Tensor::bf16([512, 2, 16, 128]).range(symmetric(e))
}
fn output(rows: Dim) -> Tensor<Real, 4> {
    Tensor::f32([2, 4, 1, 128]).with_dim(2, rows)
}
fn table() -> Tensor<Int, 2> {
    Tensor::new(Storage::U32, [2, 256]).range(bounds(0, 511))
}
fn lengths(min: i128) -> Tensor<Int, 1> {
    Tensor::new(Storage::U32, [2]).range(bounds(min, 4096))
}
fn partial() -> Tensor<Real, 5> {
    Tensor::f32([2, 2, 4, 1, 128]).with_dim(3, ROWS)
}
fn stats() -> Tensor<Real, 4> {
    Tensor::f32([2, 2, 4, 1]).with_dim(3, ROWS)
}

fn direct(arch: TargetArch, fault: Fault, max_rows: u64) -> Submission {
    let rows = Dim::bounded(0, 1, max_rows);
    let op = attention::freeze(
        attention::Tensors {
            q: q(rows, 0),
            k: kv(0),
            v: kv(0),
            table: table(),
            seq_lens: lengths(max_rows.into()),
            rows: Tensor::dim_u32(rows),
            out: output(rows),
        },
        contract(1, -6),
    )
    .unwrap();
    build(&op, config("paged_attention", arch, false), |k, op| {
        let p = *op.ports();
        let x = Inputs {
            q: p.q,
            key: p.k,
            v: p.v,
            table: p.table,
            seq: p.seq_lens,
            rows: p.rows,
        };
        pages::emit(k, x, p.out, op.math().out, None, fault)
    })
    .unwrap()
}

// 2687 keys leave at least 512 in the second split for every suffix row.
// With Q and K in ±1/8, each shifted exponential is at least one half.
pub(super) fn split(arch: TargetArch, fault: Fault) -> Submission {
    let op = pieces::freeze(
        pieces::Tensors {
            q: q(ROWS, -3),
            k: kv(-3),
            v: kv(0),
            table: table(),
            seq_lens: lengths(2687),
            rows: Tensor::dim_u32(ROWS),
            partial: partial(),
            peak: stats().tolerance(contract(1, -12).default_tolerance),
            mass: stats(),
        },
        contract(1, 2),
    )
    .unwrap();
    build(&op, config("split_attention", arch, true), |k, op| {
        let p = *op.ports();
        let x = Inputs {
            q: p.q,
            key: p.k,
            v: p.v,
            table: p.table,
            seq: p.seq_lens,
            rows: p.rows,
        };
        pages::emit(
            k,
            x,
            p.partial,
            op.math().partial,
            Some((p.peak, p.mass)),
            fault,
        )
    })
    .unwrap()
}

pub(super) fn combine(arch: TargetArch, fault: Fault) -> Submission {
    let op = normalize::freeze(
        normalize::Tensors {
            partial: partial().range(bounds(-2304, 2304)),
            peak: stats().range(bounds(-16, 16)),
            mass: stats().range(bounds(240, 2304)),
            rows: Tensor::dim_u32(ROWS),
            out: output(ROWS),
        },
        contract(1, -5),
    )
    .unwrap();
    build(&op, config("combine_attention", arch, false), |k, op| {
        let p = *op.ports();
        rescale::emit(
            k,
            Merge {
                partial: p.partial,
                peak: p.peak,
                mass: p.mass,
                rows: p.rows,
                out: p.out,
                reference: op.math().out,
            },
            fault,
        )
    })
    .unwrap()
}

#[test]
fn causal_pages() {
    for arch in super::package::TARGETS {
        for max_rows in [1, 2, 3, 4, 8, 16, 32, 64, 128] {
            let sub = direct(arch, Fault::None, max_rows);
            let frame = verikernel_format::read_spec(sub.frames().0).unwrap();
            let range = frame.domain.buffers[4].value_range.unwrap();
            assert_eq!(frame.domain.dims[0].max, max_rows);
            assert_eq!((range.lo.m, range.hi.m), (i128::from(max_rows), 4096));
            let candidate = super::package::assemble(&sub, "paged_attention", arch);
            super::package::query_tiles(&candidate, 2);
        }
    }
}

#[test]
fn paged_rejections() {
    for arch in super::package::TARGETS {
        let single = direct(arch, Fault::None, 4);
        let parts = split(arch, Fault::None);
        let merge = combine(arch, Fault::None);
        for fault in [
            Fault::Future,
            Fault::Past,
            Fault::Unchecked,
            Fault::Head,
            Fault::Table,
        ] {
            super::package::rejected(&single, &direct(arch, fault, 4));
            super::package::rejected(&parts, &split(arch, fault));
        }
        super::package::rejected(&parts, &split(arch, Fault::Overlap));
        for fault in [Fault::Scale, Fault::Mass] {
            super::package::rejected(&merge, &combine(arch, fault));
        }
    }
}

#[test]
fn page_and_suffix_bounds() {
    use verikernel_check::{Verdict, verify};
    use verikernel_format::{freeze_spec, read_spec};
    for arch in super::package::TARGETS {
        for (sub, buf, lo, hi) in [
            (direct(arch, Fault::None, 4), 3, 0, 512), // one physical page beyond storage
            (direct(arch, Fault::None, 4), 4, 4, 4097), // next logical page has no entry
            (direct(arch, Fault::None, 1), 4, 0, 4096), // decode needs at least the current key
            (direct(arch, Fault::None, 4), 4, 3, 4096), // fewer keys than suffix rows
            (split(arch, Fault::None), 4, 2175, 4096), // empty second split on the first row
            (split(arch, Fault::None), 4, 2686, 4096), // second split too short for the mass bound
            (split(arch, Fault::None), 0, -1, 1),      // score outside the split envelope
            (combine(arch, Fault::None), 2, 0, 2304),  // division could receive zero mass
        ] {
            let (s, p, l) = sub.frames();
            let mut spec = read_spec(s).unwrap();
            spec.domain.buffers[buf].value_range = Some(bounds(lo, hi));
            let changed = freeze_spec(&spec).unwrap();
            for advice in [None, Some(&sub.hints())] {
                assert!(matches!(
                    verify(&changed, p, l, advice).verdict,
                    Verdict::Fail(_) | Verdict::Inconclusive(_)
                ));
            }
        }
    }
}

pub(super) fn decomposition(
    a: &Submission,
    b: &Submission,
) -> (Vec<u8>, verimath_model::graph::GraphSpec) {
    use super::contraction::{call, slot};
    use verikernel_format::{freeze_spec, read_spec};
    use verimath_model::graph::{GraphSpec, SlotKind};
    let op = attention::freeze(
        attention::Tensors {
            q: q(ROWS, -3),
            k: kv(-3),
            v: kv(0),
            table: table(),
            seq_lens: lengths(2687),
            rows: Tensor::dim_u32(ROWS),
            out: output(ROWS),
        },
        contract(1, -4),
    )
    .unwrap();
    let r = op.data();
    let first = read_spec(a.frames().0).unwrap();
    let second = read_spec(b.frames().0).unwrap();
    let mut slots = Vec::new();
    for i in 0..5 {
        slots.push(slot(r, i, SlotKind::ExternalIn { ref_buf: i as u32 }));
    }
    slots.push(slot(r, 5, SlotKind::ExternalOut { ref_buf: 5 }));
    for i in 5..8 {
        slots.push(slot(&first, i, SlotKind::Intermediate));
    }
    let calls = vec![
        call(&first, vec![0, 1, 2, 3, 4, 6, 7, 8]),
        call(&second, vec![6, 7, 8, 5]),
    ];
    let graph = GraphSpec {
        slots,
        calls,
        states: vec![],
    };
    verimath_check::verigraph::check_graph_well_formed(r, &graph)
        .expect("well-formed split attention");
    (freeze_spec(r).unwrap(), graph)
}
