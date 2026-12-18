//! One converged `.sync.aligned.m8n8.x4[.trans].shared.b16` transfer. Supply the
//! reached warp in physical order, the declared physical byte range for this
//! binding, and the CTA image visible at this instruction. Matching PCs do not
//! establish convergence, ownership, or visibility. No layout is assigned here.
//! Shared halves and footprints are keyed by **byte offset**: a key `a` denotes
//! bytes `[a,a+2)` in little-endian order. Absence means uninitialized.
use super::rounds::*;
use super::*;
use vstd::set_lib::*;

mod controls;
pub mod values;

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

pub proof fn lemma_matrix_slot(trans: bool, p: int, col: int)
    requires
        0 <= p < 32,
        0 <= col < 8,
    ensures
        ({
            let (lane, i, h) = matrix_slot(trans, p, col);
            &&& 0 <= lane < 32 && 0 <= i < 4 && 0 <= h < 2
            &&& matrix_coord(trans, lane, i, h) == (p, col)
        }),
{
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

pub proof fn lemma_matrix_coord(
    range: SharedRange,
    pre: WarpState,
    addr: Reg32,
    trans: bool,
    lane: int,
    i: int,
    h: int,
)
    requires
        valid_rows(range, pre, addr),
        0 <= lane < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        ({
            let r = rows(pre, addr);
            let (p, col) = matrix_coord(trans, lane, i, h);
            let a = matrix_addr(r, trans, lane, i, h);
            &&& 0 <= p < 32 && 0 <= col < 8
            &&& matrix_slot(trans, p, col) == (lane, i, h)
            &&& spec_current_r(pre.threads[p], addr) == Ok(r[p])
            &&& r[p] % 16 == 0 && range.base <= r[p] && r[p] + 16 <= range.base + range.bytes
            &&& a == r[p] + 2 * col && a % 2 == 0 && a + 2 <= 4294967296
            &&& in_row(r, p, a) && footprint(r).contains(a)
        }),
{
    let r = rows(pre, addr);
    let (p, col) = matrix_coord(trans, lane, i, h);
    let a = matrix_addr(r, trans, lane, i, h);
    assert(r[p] % 16 == 0);
    assert(in_row(r, p, a));
    lemma_int_range(0, 4294967296);
}

/// Every reported access has a data slot. Even a repeated read retains its
/// individual routing through `matrix_coord`; only the footprint is a set.
pub proof fn lemma_footprint(range: SharedRange, pre: WarpState, addr: Reg32, trans: bool, a: int)
    requires
        valid_rows(range, pre, addr),
        footprint(rows(pre, addr)).contains(a),
    ensures
        range.base <= a && a + 2 <= range.base + range.bytes && a % 2 == 0,
        exists|l: int, i: int, h: int|
            0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 && #[trigger] matrix_addr(
                rows(pre, addr),
                trans,
                l,
                i,
                h,
            ) == a,
{
    let r = rows(pre, addr);
    let p = choose|p: int| in_row(r, p, a);
    let col = (a - r[p]) / 2;
    lemma_matrix_slot(trans, p, col);
    let (l, i, h) = matrix_slot(trans, p, col);
    assert(matrix_addr(r, trans, l, i, h) == a);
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

/// A store only advances the PCs. The domain union records initialization as
/// well as overwrites, even when a new half is equal to the previous one.
pub proof fn lemma_store_frame(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    out: Transfer,
    addr: Reg32,
    src: [Reg32; 4],
    trans: bool,
)
    requires
        matrix_step(lines, contexts, range, pre, shared) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
    ensures
        full(out.warp),
        out.warp.ideals == pre.ideals && out.warp.traces == pre.traces,
        forall|l: int|
            0 <= l < 32 ==> #[trigger] out.warp.threads[l] == spec_with_pc(
                pre.threads[l],
                pre.threads[l].pc + 1,
            ),
        pre.threads[0].pc + 1 < lines.len() ==> warp_ready(lines, out.warp.threads),
        rows(out.warp, addr) == rows(pre, addr),
        valid_rows(range, out.warp, addr),
        out.reads == Set::<int>::empty() && out.writes == footprint(rows(pre, addr)),
        out.shared.dom() == shared.dom().union(out.writes),
        valid_shared(out.shared),
        forall|a: int| !out.writes.contains(a) ==> #[trigger] out.shared.get(a) == shared.get(a),
{
    assert(rows(out.warp, addr) =~= rows(pre, addr));
    assert forall|a: int| #[trigger] out.shared.dom().contains(a) implies 0 <= a && a % 2 == 0 && a
        + 2 <= 4294967296 by {
        if out.writes.contains(a) {
            lemma_footprint(range, pre, addr, trans, a);
        }
    }
}

proof fn unique_provider(r: Seq<int>, p: int, a: int)
    requires
        disjoint_rows(r),
        in_row(r, p, a),
    ensures
        (choose|q: int| in_row(r, q, a)) == p,
{
    let q = choose|q: int| in_row(r, q, a);
    assert(in_row(r, q, a));
}

/// Distinct data slots cannot name the same physical half of a valid store.
/// This is uniqueness of the writer, not merely agreement of the values.
pub proof fn lemma_store_half(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    out: Transfer,
    addr: Reg32,
    src: [Reg32; 4],
    trans: bool,
    l: int,
    i: int,
    h: int,
)
    requires
        matrix_step(lines, contexts, range, pre, shared) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
        0 <= l < 32,
        0 <= i < 4,
        0 <= h < 2,
    ensures
        ({
            let r = rows(pre, addr);
            let a = matrix_addr(r, trans, l, i, h);
            let word = spec_current_r(pre.threads[l], src[i]);
            &&& word is Ok && 0 <= word->Ok_0 <= u32::MAX
            &&& out.writes.contains(a)
            &&& out.shared.get(a) == Some(bf16_half(word->Ok_0 as u32, h))
            &&& forall|k: int, j: int, b: int|
                0 <= k < 32 && 0 <= j < 4 && 0 <= b < 2 && #[trigger] matrix_addr(r, trans, k, j, b)
                    == a ==> (k, j, b) == (l, i, h)
        }),
{
    let r = rows(pre, addr);
    let a = matrix_addr(r, trans, l, i, h);
    let (p, col) = matrix_coord(trans, l, i, h);
    lemma_matrix_coord(range, pre, addr, trans, l, i, h);
    unique_provider(r, p, a);
    assert(pre.threads[l].pc == pre.threads[0].pc);
    assert(spec_current_r(pre.threads[l], src[i]) is Ok);
    assert forall|k: int, j: int, b: int|
        0 <= k < 32 && 0 <= j < 4 && 0 <= b < 2 && #[trigger] matrix_addr(r, trans, k, j, b)
            == a implies (k, j, b) == (l, i, h) by {
        lemma_matrix_coord(range, pre, addr, trans, k, j, b);
        let (q, c) = matrix_coord(trans, k, j, b);
        unique_provider(r, q, a);
        assert(q == p && col == c);
    }
}

/// All four results use the old addresses. A destination may alias `addr`
/// and need not be initialized unless it is also the address source.
pub proof fn lemma_load_word(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    out: Transfer,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
    l: int,
    i: int,
)
    requires
        matrix_step(lines, contexts, range, pre, shared) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
        0 <= l < 32,
        0 <= i < 4,
    ensures
        full(out.warp),
        out.warp.ideals == pre.ideals && out.warp.traces == pre.traces,
        out.shared == shared && out.writes == Set::<int>::empty(),
        out.reads == footprint(rows(pre, addr)) && out.reads.subset_of(shared.dom()),
        ({
            let r = rows(pre, addr);
            let lo = matrix_addr(r, trans, l, i, 0);
            let hi = matrix_addr(r, trans, l, i, 1);
            let s = pre.threads[l];
            let t = out.warp.threads[l];
            &&& out.reads.contains(lo) && out.reads.contains(hi)
            &&& spec_current_r(t, d[i]) == Ok(shared[lo] as int + 65536 * shared[hi] as int)
            &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
            &&& t.pc == s.pc + 1 && t.scalar_ordinal == s.scalar_ordinal
            &&& t.p == s.p && t.h == s.h && t.rd == s.rd && t.f == s.f && t.mem == s.mem
            &&& forall|id: int|
                0 <= id < s.r.len() && id != d[0].id && id != d[1].id && id != d[2].id && id
                    != d[3].id ==> #[trigger] t.r[id] == s.r[id]
        }),
{
    lemma_matrix_coord(range, pre, addr, trans, l, i, 0);
    lemma_matrix_coord(range, pre, addr, trans, l, i, 1);
    assert(pre.threads[l].pc == pre.threads[0].pc);
    assert(d[3].id < pre.threads[l].r.len());
    assert(i == 0 || i == 1 || i == 2 || i == 3);
    assert(spec_opt_seq_bounded(out.warp.threads[l].r, 4294967296));
}

/// Immediate store/load through the same address register and orientation.
/// No premise about the load succeeding or the old shared image being initialized.
pub proof fn lemma_round_trip(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    mid: Transfer,
    addr: Reg32,
    src: [Reg32; 4],
    d: [Reg32; 4],
    trans: bool,
) -> (out: Transfer)
    requires
        matrix_step(lines, contexts, range, pre, shared) == Some(mid),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
        pre.threads[0].pc + 1 < lines.len(),
        lines[pre.threads[0].pc as int + 1] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
        destinations(pre, d),
    ensures
        matrix_step(lines, contexts, range, mid.warp, mid.shared) == Some(out),
        out.reads == mid.writes && out.shared == mid.shared,
        forall|l: int, i: int|
            0 <= l < 32 && 0 <= i < 4 ==> #[trigger] spec_current_r(out.warp.threads[l], d[i])
                == spec_current_r(pre.threads[l], src[i]),
{
    lemma_store_frame(lines, contexts, range, pre, shared, mid, addr, src, trans);
    assert(warp_ready(lines, mid.warp.threads));
    assert(destinations(mid.warp, d));
    assert(mid.writes.subset_of(mid.shared.dom()));
    let next = matrix_step(lines, contexts, range, mid.warp, mid.shared);
    assert(next is Some);
    let out = next->Some_0;
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies #[trigger] spec_current_r(
        out.warp.threads[l],
        d[i],
    ) == spec_current_r(pre.threads[l], src[i]) by {
        lemma_store_half(lines, contexts, range, pre, shared, mid, addr, src, trans, l, i, 0);
        lemma_store_half(lines, contexts, range, pre, shared, mid, addr, src, trans, l, i, 1);
        lemma_load_word(lines, contexts, range, mid.warp, mid.shared, out, addr, d, trans, l, i);
        let word = spec_current_r(pre.threads[l], src[i])->Ok_0 as u32;
        lemma_packed_pair(word, bf16_half(word, 0), bf16_half(word, 1));
    }
    out
}

} // verus!
