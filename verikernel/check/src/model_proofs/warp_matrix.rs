//! Verified proof lemmas for `warp_matrix` declarative specifications.
pub mod matrix {
    use verikernel_model::fragments::*;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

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

pub(crate) proof fn unique_provider(r: Seq<int>, p: int, a: int)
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

} // verus!
}

pub mod values {
    use crate::model_proofs::fragments::core::*;
    use crate::model_proofs::warp_matrix::matrix::*;
    use verikernel_model::fragments::*;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::matrix::values::*;
    use verikernel_model::warp::matrix::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;
    use vstd::set_lib::*;

    verus! {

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

} // verus!
}
