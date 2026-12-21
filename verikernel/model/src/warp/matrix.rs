//! One converged `.sync.aligned.m8n8.x4[.trans].shared.b16` transfer. Supply the
//! reached warp in physical order, the declared physical byte range for this
//! binding, and the CTA image visible at this instruction. Matching PCs do not
//! establish convergence, ownership, or visibility. No layout is assigned here.
//! Shared halves and footprints are keyed by **byte offset**: a key `a` denotes
//! bytes `[a,a+2)` in little-endian order. Absence means uninitialized.
use super::rounds::*;
use super::*;
use vstd::set_lib::*;

verus! {

pub ghost struct SharedRange {
    pub base: u32,
    pub bytes: nat,
}

pub ghost struct Transfer {
    pub warp: WarpState,
    pub shared: Map<int, u16>,
    pub reads: Set<int>,
    pub writes: Set<int>,
}

/// The CTA image may include other regions but never two overlapping halves.
pub open spec fn valid_shared(shared: Map<int, u16>) -> bool {
    forall|a: int| #[trigger]
        shared.dom().contains(a) ==> 0 <= a && a % 2 == 0 && a + 2 <= 4294967296
}

/// (address-provider lane, physical column) for a data lane, operand position
/// and half. Eight consecutive providers supply one matrix, even with `.trans`.
pub open spec fn matrix_coord(trans: bool, lane: int, i: int, h: int) -> (int, int) {
    let g = lane / 4;
    let t = 2 * (lane % 4) + h;
    if trans {
        (8 * i + t, g)
    } else {
        (8 * i + g, t)
    }
}

/// Inverse: (data lane, operand position, half) for one physical cell.
pub open spec fn matrix_slot(trans: bool, p: int, col: int) -> (int, int, int) {
    let row = p % 8;
    let (g, t) = if trans {
        (col, row)
    } else {
        (row, col)
    };
    (4 * g + t / 2, p / 8, t % 2)
}

/// Snapshot all row addresses, including when `addr` is itself a destination.
pub open spec fn rows(pre: WarpState, addr: Reg32) -> Seq<int> {
    Seq::new(32, |p: int| spec_current_r(pre.threads[p], addr)->Ok_0)
}

pub open spec fn valid_rows(range: SharedRange, pre: WarpState, addr: Reg32) -> bool {
    &&& range.base + range.bytes <= 4294967296
    &&& forall|p: int|
        0 <= p < 32 ==> {
            let a = #[trigger] rows(pre, addr)[p];
            &&& spec_current_r(pre.threads[p], addr) == Ok(a)
            &&& a % 16 == 0 && range.base <= a && a + 16 <= range.base + range.bytes
        }
}

pub open spec fn disjoint_rows(r: Seq<int>) -> bool {
    forall|p: int, q: int|
        #![trigger r[p], r[q]]
        0 <= p < 32 && 0 <= q < 32 && p != q ==> r[p] + 16 <= r[q] || r[q] + 16 <= r[p]
}

pub open spec fn in_row(r: Seq<int>, p: int, a: int) -> bool {
    0 <= p < 32 && r[p] <= a < r[p] + 16 && a % 2 == 0
}

/// Physical half starts, not register IDs, matrix indices, or region-relative keys.
pub open spec fn footprint(r: Seq<int>) -> Set<int> {
    set_int_range(0, 4294967296).filter(|a: int| exists|p: int| in_row(r, p, a))
}

pub open spec fn matrix_addr(r: Seq<int>, trans: bool, lane: int, i: int, h: int) -> int {
    let (p, col) = matrix_coord(trans, lane, i, h);
    r[p] + 2 * col
}

/// Store source positions may repeat and may include the address register.
pub open spec fn sources(pre: WarpState, src: [Reg32; 4]) -> bool {
    forall|l: int, i: int|
        0 <= l < 32 && 0 <= i < 4 ==> #[trigger] spec_current_r(pre.threads[l], src[i]) is Ok
}

pub open spec fn destinations(pre: WarpState, d: [Reg32; 4]) -> bool {
    &&& d[0].id != d[1].id && d[0].id != d[2].id && d[0].id != d[3].id
    &&& d[1].id != d[2].id && d[1].id != d[3].id && d[2].id != d[3].id
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let n = #[trigger] pre.threads[l].r.len();
            d[0].id < n && d[1].id < n && d[2].id < n && d[3].id < n
        }
}

pub open spec fn stored(
    pre: WarpState,
    shared: Map<int, u16>,
    r: Seq<int>,
    src: [Reg32; 4],
    trans: bool,
) -> Map<int, u16> {
    let writes = footprint(r);
    Map::new(
        shared.dom().union(writes),
        |a: int|
            {
                if writes.contains(a) {
                    let p = choose|p: int| in_row(r, p, a);
                    let (l, i, h) = matrix_slot(trans, p, (a - r[p]) / 2);
                    bf16_half(spec_current_r(pre.threads[l], src[i])->Ok_0 as u32, h)
                } else {
                    shared[a]
                }
            },
    )
}

pub open spec fn packed(shared: Map<int, u16>, r: Seq<int>, trans: bool, l: int, i: int) -> int {
    shared[matrix_addr(r, trans, l, i, 0)] as int + 65536 * shared[matrix_addr(
        r,
        trans,
        l,
        i,
        1,
    )] as int
}

pub open spec fn loaded(
    s: ThreadState,
    shared: Map<int, u16>,
    r: Seq<int>,
    d: [Reg32; 4],
    trans: bool,
    l: int,
) -> ThreadState {
    let t = spec_set_r(s, d[0].id, packed(shared, r, trans, l, 0));
    let t = spec_set_r(t, d[1].id, packed(shared, r, trans, l, 1));
    let t = spec_set_r(t, d[2].id, packed(shared, r, trans, l, 2));
    let t = spec_set_r(t, d[3].id, packed(shared, r, trans, l, 3));
    spec_with_pc(t, s.pc + 1)
}

/// No scalar fallback or partial update. The two footprint sets are separate
/// from the global traces; these instructions touch no F32 ideal overrides.
pub open spec fn matrix_step(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
) -> Option<Transfer> {
    if !participants(contexts) || !full(pre) || !warp_ready(lines, pre.threads) || !valid_shared(
        shared,
    ) {
        None
    } else {
        match lines[pre.threads[0].pc as int] {
            FlatPtxLine::Inst { inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans } } => {
                let r = rows(pre, addr_r);
                if valid_rows(range, pre, addr_r) && disjoint_rows(r) && sources(pre, vals_r4) {
                    let threads = Seq::new(
                        32,
                        |l: int| spec_with_pc(pre.threads[l], pre.threads[l].pc + 1),
                    );
                    Some(
                        Transfer {
                            warp: WarpState { threads, ..pre },
                            shared: stored(pre, shared, r, vals_r4, trans),
                            reads: Set::empty(),
                            writes: footprint(r),
                        },
                    )
                } else {
                    None
                }
            },
            FlatPtxLine::Inst { inst: KernelInst::LdMatrixX4B16 { addr_r, dst_r4, trans } } => {
                let r = rows(pre, addr_r);
                if valid_rows(range, pre, addr_r) && destinations(pre, dst_r4) && footprint(
                    r,
                ).subset_of(shared.dom()) {
                    let threads = Seq::new(
                        32,
                        |l: int| loaded(pre.threads[l], shared, r, dst_r4, trans, l),
                    );
                    Some(
                        Transfer {
                            warp: WarpState { threads, ..pre },
                            shared,
                            reads: footprint(r),
                            writes: Set::empty(),
                        },
                    )
                } else {
                    None
                }
            },
            _ => None,
        }
    }
}

} // verus!
/// Exact halves accompanying one physical matrix transfer. These are partial
/// views of the reached state, not a decoder or a source of visibility. The
/// caller supplies the matching shared images and dynamic participation.
pub mod values {
    use super::*;
    use verimath_model::analysis::Cut;

    verus! {

pub ghost struct MatrixValues {
    pub packed: Seq<Map<(u32, int), Cut>>,
    pub shared: Map<int, Cut>,
}

pub ghost struct ValueTransfer {
    pub physical: Transfer,
    pub values: MatrixValues,
}

/// Only the halves of actual store sources need mathematical values.
pub open spec fn packed_sources(v: MatrixValues, src: [Reg32; 4]) -> bool {
    &&& v.packed.len() == 32
    &&& forall|l: int, i: int, h: int|
        0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 ==> #[trigger] v.packed[l].dom().contains(
            (src[i].id, h),
        )
}

/// Invert the physical address relation only on the actual write footprint.
/// `lemma_footprint` gives existence and `lemma_store_half` gives uniqueness.
pub open spec fn stored_values(
    v: MatrixValues,
    writes: Set<int>,
    r: Seq<int>,
    src: [Reg32; 4],
    trans: bool,
) -> Map<int, Cut> {
    Map::new(
        v.shared.dom().union(writes),
        |a: int|
            {
                if writes.contains(a) {
                    let (l, i, h) = choose|l: int, i: int, h: int|
                        0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 && #[trigger] matrix_addr(
                            r,
                            trans,
                            l,
                            i,
                            h,
                        ) == a;
                    v.packed[l][(src[i].id, h)]
                } else {
                    v.shared[a]
                }
            },
    )
}

pub open spec fn destination(d: [Reg32; 4], id: u32) -> bool {
    d[0].id == id || d[1].id == id || d[2].id == id || d[3].id == id
}

/// Replace every destination from the same pre-load image, including when a
/// destination supplied the row addresses. Never reuse an old half.
pub open spec fn loaded_values(v: MatrixValues, r: Seq<int>, d: [Reg32; 4], trans: bool) -> Seq<
    Map<(u32, int), Cut>,
> {
    Seq::new(
        32,
        |l: int|
            Map::new(
                v.packed[l].dom().filter(|k: (u32, int)| !destination(d, k.0)).union(
                    set![
                        (d[0].id, 0int), (d[0].id, 1int), (d[1].id, 0int), (d[1].id, 1int),
                        (d[2].id, 0int), (d[2].id, 1int), (d[3].id, 0int), (d[3].id, 1int),
                    ],
                ),
                |k: (u32, int)|
                    if destination(d, k.0) {
                        let i = choose|i: int| 0 <= i < 4 && #[trigger] d[i].id == k.0;
                        v.shared[matrix_addr(r, trans, l, i, k.1)]
                    } else {
                        v.packed[l][k]
                    },
            ),
    )
}

/// A missing mathematical operand blocks this projection, not the physical
/// instruction. Neither load nor store consults the old destination values.
pub open spec fn matrix_value_step(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
) -> Option<ValueTransfer> {
    match matrix_step(lines, contexts, range, pre, shared) {
        None => None,
        Some(physical) => match lines[pre.threads[0].pc as int] {
            FlatPtxLine::Inst {
                inst: KernelInst::StMatrixX4B16 { addr_r, vals_r4, trans },
            } if packed_sources(v, vals_r4) => Some(
                ValueTransfer {
                    physical,
                    values: MatrixValues {
                        shared: stored_values(
                            v,
                            physical.writes,
                            rows(pre, addr_r),
                            vals_r4,
                            trans,
                        ),
                        ..v
                    },
                },
            ),
            FlatPtxLine::Inst {
                inst: KernelInst::LdMatrixX4B16 { addr_r, dst_r4, trans },
            } if v.packed.len() == 32 && physical.reads.subset_of(v.shared.dom()) => Some(
                ValueTransfer {
                    physical,
                    values: MatrixValues {
                        packed: loaded_values(v, rows(pre, addr_r), dst_r4, trans),
                        ..v
                    },
                },
            ),
            _ => None,
        },
    }
}

} // verus!
}
