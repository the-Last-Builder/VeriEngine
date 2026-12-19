//! Exact halves accompanying one physical matrix transfer. These are partial
//! views of the reached state, not a decoder or a source of visibility. The
//! caller supplies the matching shared images and dynamic participation.
use super::*;
use verimath_model::analysis::Cut;

mod controls;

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

pub proof fn lemma_store_defined(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    addr: Reg32,
    src: [Reg32; 4],
    trans: bool,
)
    requires
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
    ensures
        matrix_value_step(lines, contexts, range, pre, shared, v) is Some <==> participants(
            contexts,
        ) && full(pre) && warp_ready(lines, pre.threads) && valid_shared(shared) && valid_rows(
            range,
            pre,
            addr,
        ) && disjoint_rows(rows(pre, addr)) && sources(pre, src) && packed_sources(v, src),
{
}

pub proof fn lemma_load_defined(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
)
    requires
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
    ensures
        matrix_value_step(lines, contexts, range, pre, shared, v) is Some <==> participants(
            contexts,
        ) && full(pre) && warp_ready(lines, pre.threads) && valid_shared(shared) && valid_rows(
            range,
            pre,
            addr,
        ) && destinations(pre, d) && v.packed.len() == 32 && footprint(rows(pre, addr)).subset_of(
            shared.dom(),
        ) && footprint(rows(pre, addr)).subset_of(v.shared.dom()),
{
}

pub proof fn lemma_store_values(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    out: ValueTransfer,
    addr: Reg32,
    src: [Reg32; 4],
    trans: bool,
    l: int,
    i: int,
    h: int,
)
    requires
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
        0 <= l < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        matrix_step(lines, contexts, range, pre, shared) == Some(out.physical),
        out.values.packed == v.packed,
        out.values.shared.dom() == v.shared.dom().union(out.physical.writes),
        v.shared.dom().subset_of(shared.dom()) ==> out.values.shared.dom().subset_of(
            out.physical.shared.dom(),
        ),
        forall|a: int|
            !out.physical.writes.contains(a) ==> #[trigger] out.values.shared.get(a)
                == v.shared.get(a),
        ({
            let a = matrix_addr(rows(pre, addr), trans, l, i, h);
            let word = spec_current_r(pre.threads[l], src[i]);
            let k = (src[i].id, h);
            &&& out.physical.writes.contains(a)
            &&& word is Ok && 0 <= word->Ok_0 <= u32::MAX
            &&& out.physical.shared.get(a) == Some(bf16_half(word->Ok_0 as u32, h))
            &&& v.packed[l].dom().contains(k)
            &&& out.values.shared.get(a) == Some(v.packed[l][k])
        }),
{
    let r = rows(pre, addr);
    let a = matrix_addr(r, trans, l, i, h);
    lemma_store_frame(lines, contexts, range, pre, shared, out.physical, addr, src, trans);
    lemma_store_half(lines, contexts, range, pre, shared, out.physical, addr, src, trans, l, i, h);
    lemma_footprint(range, pre, addr, trans, a);
    let (k, j, b) = choose|k: int, j: int, b: int|
        0 <= k < 32 && 0 <= j < 4 && 0 <= b < 2 && #[trigger] matrix_addr(r, trans, k, j, b) == a;
    assert(matrix_addr(r, trans, k, j, b) == a);
    assert((k, j, b) == (l, i, h));
}

pub proof fn lemma_load_values(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    out: ValueTransfer,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
    l: int,
    i: int,
    h: int,
)
    requires
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
        0 <= l < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        matrix_step(lines, contexts, range, pre, shared) == Some(out.physical),
        out.values.shared == v.shared,
        out.values.packed.len() == 32,
        out.physical.reads.subset_of(v.shared.dom()),
        forall|k: (u32, int)| #[trigger]
            out.values.packed[l].dom().contains(k) <==> if destination(d, k.0) {
                0 <= k.1 < 2
            } else {
                v.packed[l].dom().contains(k)
            },
        forall|k: (u32, int)|
            !destination(d, k.0) ==> #[trigger] out.values.packed[l].get(k) == v.packed[l].get(k),
        ({
            let a = matrix_addr(rows(pre, addr), trans, l, i, h);
            let word = spec_current_r(out.physical.warp.threads[l], d[i]);
            &&& out.physical.reads.contains(a) && shared.dom().contains(a)
                && v.shared.dom().contains(a)
            &&& word is Ok && 0 <= word->Ok_0 <= u32::MAX
            &&& bf16_half(word->Ok_0 as u32, h) == shared[a]
            &&& out.values.packed[l].get((d[i].id, h)) == Some(v.shared[a])
        }),
{
    lemma_load_word(lines, contexts, range, pre, shared, out.physical, addr, d, trans, l, i);
    let r = rows(pre, addr);
    let lo = shared[matrix_addr(r, trans, l, i, 0)];
    let hi = shared[matrix_addr(r, trans, l, i, 1)];
    lemma_packed_pair((lo as int + 65536 * hi as int) as u32, lo, hi);
    assert(h == 0 || h == 1);
    assert(i == 0 || i == 1 || i == 2 || i == 3);
    assert(exists|j: int| 0 <= j < 4 && #[trigger] d[j].id == d[i].id);
    let j = choose|j: int| 0 <= j < 4 && #[trigger] d[j].id == d[i].id;
    assert(j == 0 || j == 1 || j == 2 || j == 3);
    assert(j == i);
}

/// Both orientations may vary independently. The load selects a physical cell;
/// inverting the store layout at that cell identifies its original source.
pub proof fn lemma_value_round_trip(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    addr: Reg32,
    src: [Reg32; 4],
    d: [Reg32; 4],
    st: bool,
    ld: bool,
    l: int,
    i: int,
    h: int,
) -> (result: (ValueTransfer, ValueTransfer))
    requires
        participants(contexts),
        full(pre),
        warp_ready(lines, pre.threads),
        valid_shared(shared),
        valid_rows(range, pre, addr),
        disjoint_rows(rows(pre, addr)),
        sources(pre, src),
        packed_sources(v, src),
        destinations(pre, d),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans: st },
        }),
        pre.threads[0].pc + 1 < lines.len(),
        lines[pre.threads[0].pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans: ld },
        }),
        0 <= l < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        ({
            let (mid, out) = result;
            let (p, col) = matrix_coord(ld, l, i, h);
            let (k, j, b) = matrix_slot(st, p, col);
            let from = spec_current_r(pre.threads[k], src[j]);
            let to = spec_current_r(out.physical.warp.threads[l], d[i]);
            &&& matrix_value_step(lines, contexts, range, pre, shared, v) == Some(mid)
            &&& matrix_value_step(
                lines,
                contexts,
                range,
                mid.physical.warp,
                mid.physical.shared,
                mid.values,
            ) == Some(out)
            &&& out.physical.reads == mid.physical.writes && out.physical.shared
                == mid.physical.shared
            &&& out.values.shared == mid.values.shared
            &&& 0 <= k < 32 && 0 <= j < 4 && 0 <= b < 2
            &&& st == ld ==> (k, j, b) == (l, i, h)
            &&& from is Ok && to is Ok && bf16_half(to->Ok_0 as u32, h) == bf16_half(
                from->Ok_0 as u32,
                b,
            )
            &&& v.packed[k].dom().contains((src[j].id, b))
            &&& out.values.packed[l].get((d[i].id, h)) == Some(v.packed[k][(src[j].id, b)])
        }),
{
    lemma_store_defined(lines, contexts, range, pre, shared, v, addr, src, st);
    let mid = matrix_value_step(lines, contexts, range, pre, shared, v)->Some_0;
    let t = mid.physical;
    lemma_matrix_coord(range, pre, addr, ld, l, i, h);
    let (p, col) = matrix_coord(ld, l, i, h);
    lemma_matrix_slot(st, p, col);
    let (k, j, b) = matrix_slot(st, p, col);
    lemma_store_values(lines, contexts, range, pre, shared, v, mid, addr, src, st, k, j, b);
    lemma_store_frame(lines, contexts, range, pre, shared, t, addr, src, st);
    assert(warp_ready(lines, t.warp.threads));
    assert(destinations(t.warp, d));
    assert(t.writes.subset_of(t.shared.dom()));
    assert(t.writes.subset_of(mid.values.shared.dom()));
    lemma_load_defined(lines, contexts, range, t.warp, t.shared, mid.values, addr, d, ld);
    let next = matrix_value_step(lines, contexts, range, t.warp, t.shared, mid.values);
    assert(next is Some);
    let out = next->Some_0;
    lemma_load_values(
        lines,
        contexts,
        range,
        t.warp,
        t.shared,
        mid.values,
        out,
        addr,
        d,
        ld,
        l,
        i,
        h,
    );
    assert(matrix_addr(rows(t.warp, addr), ld, l, i, h) == matrix_addr(
        rows(pre, addr),
        st,
        k,
        j,
        b,
    ));
    (mid, out)
}

} // verus!
