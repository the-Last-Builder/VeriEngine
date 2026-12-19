//! Commit a reached x4 transfer. The caller checks all provider addresses on
//! the pre-instruction warp, before even an aliased load destination changes.
use super::{exchange, values, x4_load_pair, x4_store_row, Float};
use crate::model_proofs::warp_matrix::matrix::*;
use crate::model_proofs::warp_matrix::values::*;
use crate::scalar::address::{self, shared, AddrBank};
use crate::scalar::float::packed::*;
use verikernel_model::fragments::*;
use verikernel_model::ir::*;
use verikernel_model::launch::{placement::Placement, CoreLaunch};
use verikernel_model::operational::*;
use verikernel_model::warp::{
    self,
    matrix::{values::*, *},
    rounds::*,
};
use verimath_check::numerics::affine::Cell;
use verimath_model::analysis::Cut;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

pub open spec fn gathered(
    bank: &[Vec<Option<[Float; 2]>>],
    inst: KernelInst,
    image: Seq<[Float; 8]>,
) -> bool {
    &&& image.len() == 32
    &&& inst matches KernelInst::StMatrixX4B16 { vals_r4, trans, .. } && {
        forall|p: int|
            0 <= p < 32 ==> exchange::store_gather(bank, vals_r4, trans, p, #[trigger] image[p])
    }
}

/// Store rows are indexed by address provider, not by register or byte offset.
pub fn store_rows(bank: &[Vec<Option<[Float; 2]>>], inst: &KernelInst) -> (out: Option<
    Vec<[Float; 8]>,
>)
    ensures
        out is Some ==> gathered(bank, *inst, out->Some_0@),
{
    let KernelInst::StMatrixX4B16 { vals_r4, trans, .. } = inst else { return None };
    let mut image = Vec::with_capacity(32);
    while image.len() < 32
        invariant
            image.len() <= 32,
            forall|p: int|
                0 <= p < image.len() ==> exchange::store_gather(
                    bank,
                    *vals_r4,
                    *trans,
                    p,
                    #[trigger] image@[p],
                ),
        decreases 32 - image.len(),
    {
        let row = x4_store_row(bank, vals_r4, *trans, image.len())?;
        image.push(row);
    }
    Some(image)
}

proof fn lemma_sources(
    range: SharedRange,
    pre: WarpState,
    v: MatrixValues,
    addr: Reg32,
    src: [Reg32; 4],
    trans: bool,
    bank: &[Vec<Option<[Float; 2]>>],
    image: &[[Float; 8]],
    at: spec_fn(Cell) -> real,
)
    requires
        valid_rows(range, pre, addr),
        values::represents(bank, pre, v.packed, at),
        gathered(bank, KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans }, image@),
    ensures
        sources(pre, src),
        packed_sources(v, src),
{
    assert forall|l: int, i: int, h: int|
        #![trigger v.packed[l].dom().contains((src[i].id, h))]
        0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 implies {
        &&& spec_current_r(pre.threads[l], src[i]) is Ok
        &&& v.packed[l].dom().contains((src[i].id, h))
    } by {
        lemma_matrix_coord(range, pre, addr, trans, l, i, h);
        let (p, col) = matrix_coord(trans, l, i, h);
        assert(exchange::store_gather(bank, src, trans, p, image[p]));
        values::lemma_source(bank, pre, v.packed, at, src@, (l, i, h), image[p][col]);
    }
    assert forall|l: int, i: int| 0 <= l < 32 && 0 <= i < 4 implies #[trigger] spec_current_r(
        pre.threads[l],
        src[i],
    ) is Ok by {
        assert(v.packed[l].dom().contains((src[i].id, 0)));
    }
}

proof fn lemma_pair_frame(
    s: ThreadState,
    t: ThreadState,
    old_view: Map<(u32, int), Cut>,
    view: Map<(u32, int), Cut>,
    id: u32,
    x: [Float; 2],
    at: spec_fn(Cell) -> real,
)
    requires
        values::pair(s, old_view, id, x, at),
        id < t.r.len(),
        t.r[id as int] == s.r[id as int],
        forall|h: int| 0 <= h < 2 ==> #[trigger] view.get((id, h)) == old_view.get((id, h)),
    ensures
        values::pair(t, view, id, x, at),
{
    hide(bf16_models);
    let n = t.r[id as int]->Some_0;
    assert(t.r[id as int] == Some(n) && 0 <= n <= u32::MAX);
    assert forall|h: int|
        #![trigger view.dom().contains((id, h))]
        #![trigger x[h]]
        0 <= h < 2 implies {
        let k = (id, h);
        &&& view.dom().contains(k)
        &&& bf16_models(x[h], at, bf16_half(n as u32, h), view[k])
    } by {
        let k = (id, h);
        assert(bf16_models(x[h], at, bf16_half(n as u32, h), old_view[k]));
        assert(view.get(k) == old_view.get(k));
    }
}

/// Success of the gather supplies all register and ideal operands, even if
/// several positions name the same register. No old shared contents are needed.
pub proof fn lemma_store(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    addr: Reg32,
    src: [Reg32; 4],
    trans: bool,
    bank: &[Vec<Option<[Float; 2]>>],
    image: &[[Float; 8]],
    at: spec_fn(Cell) -> real,
) -> (out: ValueTransfer)
    requires
        participants(contexts),
        warp::warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
        valid_shared(shared),
        valid_rows(range, pre, addr),
        disjoint_rows(rows(pre, addr)),
        values::represents(bank, pre, v.packed, at),
        gathered(bank, KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans }, image@),
    ensures
        sources(pre, src),
        packed_sources(v, src),
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        matrix_step(lines, contexts, range, pre, shared) == Some(out.physical),
        out.physical.writes == footprint(rows(pre, addr)),
        exchange::represents_rows(image, pre, addr, out.physical.shared, out.values.shared, at),
        forall|p: int, col: int|
            0 <= p < 32 && 0 <= col < 8 ==> #[trigger] out.physical.writes.contains(
                rows(pre, addr)[p] + 2 * col,
            ),
        forall|a: int| #[trigger]
            out.physical.writes.contains(a) ==> exists|p: int, col: int|
                0 <= p < 32 && 0 <= col < 8 && a == rows(pre, addr)[p] + 2 * col
                    && exchange::shared_cell(
                    out.physical.shared,
                    out.values.shared,
                    a,
                    #[trigger] image[p][col],
                    at,
                ),
        values::represents(bank, out.physical.warp, out.values.packed, at),
{
    hide(matrix_step);
    hide(matrix_value_step);
    hide(values::pair);
    lemma_sources(range, pre, v, addr, src, trans, bank, image, at);
    lemma_store_defined(lines, contexts, range, pre, shared, v, addr, src, trans);
    let out = matrix_value_step(lines, contexts, range, pre, shared, v)->Some_0;
    lemma_store_values(lines, contexts, range, pre, shared, v, out, addr, src, trans, 0, 0, 0);
    lemma_store_frame(lines, contexts, range, pre, shared, out.physical, addr, src, trans);
    let w = out.physical.warp;
    assert forall|l: int| 0 <= l < 32 implies {
        let row = bank[l]@;
        &&& row.len() == (#[trigger] w.threads[l]).r.len()
        &&& forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                w.threads[l],
                v.packed[l],
                id,
                row[id as int]->Some_0,
                at,
            )
    } by {
        assert(w.threads[l].r == pre.threads[l].r);
        let row = bank[l]@;
        assert forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
            w.threads[l],
            v.packed[l],
            id,
            row[id as int]->Some_0,
            at,
        ) by {
            lemma_pair_frame(
                pre.threads[l],
                w.threads[l],
                v.packed[l],
                v.packed[l],
                id,
                row[id as int]->Some_0,
                at,
            );
        }
    }
    assert forall|p: int, col: int|
        0 <= p < 32 && 0 <= col < 8 implies #[trigger] out.physical.writes.contains(
        rows(pre, addr)[p] + 2 * col,
    ) by {
        lemma_matrix_slot(trans, p, col);
        let (l, i, h) = matrix_slot(trans, p, col);
        lemma_matrix_coord(range, pre, addr, trans, l, i, h);
    }
    assert forall|p: int, col: int| 0 <= p < 32 && 0 <= col < 8 implies exchange::shared_cell(
        out.physical.shared,
        out.values.shared,
        rows(pre, addr)[p] + 2 * col,
        #[trigger] image[p][col],
        at,
    ) by {
        exchange::lemma_store(
            lines,
            contexts,
            range,
            pre,
            shared,
            v,
            out,
            addr,
            src,
            trans,
            bank,
            at,
            p,
            image[p],
            col,
        );
    }
    assert forall|a: int| #[trigger] out.physical.writes.contains(a) implies exists|
        p: int,
        col: int,
    |
        0 <= p < 32 && 0 <= col < 8 && a == rows(pre, addr)[p] + 2 * col && exchange::shared_cell(
            out.physical.shared,
            out.values.shared,
            a,
            #[trigger] image[p][col],
            at,
        ) by {
        let r = rows(pre, addr);
        lemma_footprint(range, pre, addr, trans, a);
        let (l, i, h) = choose|l: int, i: int, h: int|
            0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 && #[trigger] matrix_addr(r, trans, l, i, h)
                == a;
        lemma_matrix_coord(range, pre, addr, trans, l, i, h);
        let (p, col) = matrix_coord(trans, l, i, h);
        assert(exchange::shared_cell(out.physical.shared, out.values.shared, a, image[p][col], at));
    }
    out
}

spec fn installed(before: &AddrBank, after: &AddrBank, d: [Reg32; 4]) -> bool {
    exists|a: AddrBank, b: AddrBank, c: AddrBank|
        #![trigger shared::packed_write(&a, &b, d[1]), shared::packed_write(&b, &c, d[2])]
        shared::packed_write(before, &a, d[0]) && shared::packed_write(&a, &b, d[1])
            && shared::packed_write(&b, &c, d[2]) && shared::packed_write(&c, after, d[3])
}

pub closed spec fn committed(
    before: &AddrBank,
    after: &AddrBank,
    old_pairs: Seq<Option<[Float; 2]>>,
    pairs: Seq<Option<[Float; 2]>>,
    image: &[[Float; 8]],
    lane: int,
    inst: KernelInst,
) -> bool {
    &&& 0 <= lane < 32 && image.len() == 32
    &&& pairs.len() == old_pairs.len()
    &&& inst matches KernelInst::LdMatrixX4B16 { dst_r4: d, trans, .. } && {
        &&& d[0].id != d[1].id && d[0].id != d[2].id && d[0].id != d[3].id
        &&& d[1].id != d[2].id && d[1].id != d[3].id && d[2].id != d[3].id
        &&& installed(before, after, d)
        &&& forall|i: int|
            0 <= i < 4 ==> {
                let id = #[trigger] d[i].id;
                &&& id < pairs.len()
                &&& pairs[id as int] is Some
                &&& exchange::load_gather(image, trans, lane, i, pairs[id as int]->Some_0)
            }
        &&& forall|id: u32|
            id < pairs.len() && !destination(d, id) ==> #[trigger] pairs[id as int]
                == old_pairs[id as int]
    }
}

/// Validate both register banks and gather the four pairs before the first
/// install. The address operand may itself be one of these destinations.
pub fn load_lane(
    tags: &mut AddrBank,
    pairs: &mut Vec<Option<[Float; 2]>>,
    image: &[[Float; 8]],
    lane: usize,
    inst: &KernelInst,
) -> (ok: bool)
    ensures
        ok ==> committed(
            old(tags),
            final(tags),
            old(pairs)@,
            final(pairs)@,
            image,
            lane as int,
            *inst,
        ),
        !ok ==> *final(tags) == *old(tags) && final(pairs)@ == old(pairs)@,
{
    let KernelInst::LdMatrixX4B16 { dst_r4: d, trans, .. } = inst else { return false };
    let n = shared::r_len(tags).min(pairs.len());
    if d[0].id as usize >= n || d[1].id as usize >= n || d[2].id as usize >= n || d[3].id as usize
        >= n || d[0].id == d[1].id || d[0].id == d[2].id || d[0].id == d[3].id || d[1].id == d[2].id
        || d[1].id == d[3].id || d[2].id == d[3].id {
        return false;
    }
    let Some(x0) = x4_load_pair(image, *trans, lane, 0) else { return false };
    let Some(x1) = x4_load_pair(image, *trans, lane, 1) else { return false };
    let Some(x2) = x4_load_pair(image, *trans, lane, 2) else { return false };
    let Some(x3) = x4_load_pair(image, *trans, lane, 3) else { return false };
    if !shared::install_packed(tags, d[0]) {
        return false;
    }
    let ghost a = *tags;
    if !shared::install_packed(tags, d[1]) {
        return false;
    }
    let ghost b = *tags;
    if !shared::install_packed(tags, d[2]) {
        return false;
    }
    let ghost c = *tags;
    if !shared::install_packed(tags, d[3]) {
        return false;
    }
    pairs.set(d[0].id as usize, Some(x0));
    pairs.set(d[1].id as usize, Some(x1));
    pairs.set(d[2].id as usize, Some(x2));
    pairs.set(d[3].id as usize, Some(x3));
    proof {
        assert(installed(old(tags), tags, *d));
        assert forall|i: int| 0 <= i < 4 implies {
            let id = #[trigger] d[i].id;
            &&& id < pairs.len()
            &&& pairs@[id as int] is Some
            &&& exchange::load_gather(image, *trans, lane as int, i, pairs@[id as int]->Some_0)
        } by {
            assert(i == 0 || i == 1 || i == 2 || i == 3);
        }
    }
    true
}

proof fn lemma_installed(
    s: &OpSpec,
    launch: &CoreLaunch,
    p: Placement,
    before: &AddrBank,
    after: &AddrBank,
    ctx: ThreadContext,
    t: ThreadState,
    shared: Map<int, u16>,
    r: Seq<int>,
    d: [Reg32; 4],
    trans: bool,
    lane: int,
)
    requires
        address::placed(s, launch, p, before, ctx, t),
        installed(before, after, d),
    ensures
        address::placed(s, launch, p, after, ctx, loaded(t, shared, r, d, trans, lane)),
{
    let (a, b, c) = choose|a: AddrBank, b: AddrBank, c: AddrBank|
        #![trigger shared::packed_write(&a, &b, d[1]), shared::packed_write(&b, &c, d[2])]
        shared::packed_write(before, &a, d[0]) && shared::packed_write(&a, &b, d[1])
            && shared::packed_write(&b, &c, d[2]) && shared::packed_write(&c, after, d[3]);
    let bits = |i: int| packed(shared, r, trans, lane, i);
    shared::lemma_packed(s, launch, p, before, &a, ctx, t, d[0], bits(0));
    let u = spec_set_r(t, d[0].id, bits(0));
    shared::lemma_packed(s, launch, p, &a, &b, ctx, u, d[1], bits(1));
    let u = spec_set_r(u, d[1].id, bits(1));
    shared::lemma_packed(s, launch, p, &b, &c, ctx, u, d[2], bits(2));
    let u = spec_set_r(u, d[2].id, bits(2));
    shared::lemma_packed(s, launch, p, &c, after, ctx, u, d[3], bits(3));
    let u = spec_set_r(u, d[3].id, bits(3));
    address::lemma_frame(s, after, ctx, u, spec_with_pc(u, t.pc + 1));
}

proof fn lemma_readable(
    range: SharedRange,
    pre: WarpState,
    addr: Reg32,
    trans: bool,
    shared: Map<int, u16>,
    v: MatrixValues,
    image: &[[Float; 8]],
    at: spec_fn(Cell) -> real,
)
    requires
        valid_rows(range, pre, addr),
        exchange::represents_rows(image, pre, addr, shared, v.shared, at),
    ensures
        footprint(rows(pre, addr)).subset_of(shared.dom()),
        footprint(rows(pre, addr)).subset_of(v.shared.dom()),
{
    let r = rows(pre, addr);
    assert forall|a: int| #[trigger] footprint(r).contains(a) implies shared.dom().contains(a)
        && v.shared.dom().contains(a) by {
        lemma_footprint(range, pre, addr, trans, a);
        let (l, i, h) = choose|l: int, i: int, h: int|
            0 <= l < 32 && 0 <= i < 4 && 0 <= h < 2 && #[trigger] matrix_addr(r, trans, l, i, h)
                == a;
        lemma_matrix_coord(range, pre, addr, trans, l, i, h);
        let (provider, col) = matrix_coord(trans, l, i, h);
        assert(exchange::shared_cell(shared, v.shared, a, image[provider][col], at));
    }
}

proof fn lemma_lane_pairs(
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
    bank: &[Vec<Option<[Float; 2]>>],
    image: &[[Float; 8]],
    at: spec_fn(Cell) -> real,
    before: &AddrBank,
    after: &AddrBank,
    pairs: Seq<Option<[Float; 2]>>,
    lane: int,
)
    requires
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
        values::represents(bank, pre, v.packed, at),
        exchange::represents_rows(image, pre, addr, shared, v.shared, at),
        0 <= lane < 32,
        committed(
            before,
            after,
            bank[lane]@,
            pairs,
            image,
            lane,
            KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        ),
    ensures
        pairs.len() == out.physical.warp.threads[lane].r.len(),
        forall|id: u32|
            id < pairs.len() && (#[trigger] pairs[id as int]) is Some ==> values::pair(
                out.physical.warp.threads[lane],
                out.values.packed[lane],
                id,
                pairs[id as int]->Some_0,
                at,
            ),
{
    hide(matrix_step);
    hide(matrix_value_step);
    hide(values::pair);
    lemma_load_values(lines, contexts, range, pre, shared, v, out, addr, d, trans, lane, 0, 0);
    lemma_load_word(lines, contexts, range, pre, shared, out.physical, addr, d, trans, lane, 0);
    let t = out.physical.warp.threads[lane];
    let view = out.values.packed[lane];
    assert forall|id: u32|
        id < pairs.len() && (#[trigger] pairs[id as int]) is Some implies values::pair(
        t,
        view,
        id,
        pairs[id as int]->Some_0,
        at,
    ) by {
        let x = pairs[id as int]->Some_0;
        if destination(d, id) {
            let i = if d[0].id == id {
                0int
            } else if d[1].id == id {
                1int
            } else if d[2].id == id {
                2int
            } else {
                3int
            };
            assert(d[i].id == id);
            exchange::lemma_load(
                lines,
                contexts,
                range,
                pre,
                shared,
                v,
                out,
                addr,
                d,
                trans,
                image,
                at,
                lane,
                i,
                x,
            );
        } else {
            assert(bank[lane]@[id as int] == Some(x));
            lemma_pair_frame(pre.threads[lane], t, v.packed[lane], view, id, x, at);
        }
    }
}

/// The same pre-warp supplies all row addresses, even for repeated providers.
/// The address banks are ghost projections of the caller's actual lane states.
pub proof fn lemma_load(
    s: &OpSpec,
    launch: &CoreLaunch,
    p: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    addr: Reg32,
    d: [Reg32; 4],
    trans: bool,
    bank: &[Vec<Option<[Float; 2]>>],
    image: &[[Float; 8]],
    at: spec_fn(Cell) -> real,
    before: Seq<AddrBank>,
    after: Seq<AddrBank>,
    next: &[Vec<Option<[Float; 2]>>],
) -> (out: ValueTransfer)
    requires
        participants(contexts),
        warp::warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
        }),
        valid_shared(shared),
        valid_rows(range, pre, addr),
        values::represents(bank, pre, v.packed, at),
        exchange::represents_rows(image, pre, addr, shared, v.shared, at),
        before.len() == 32 && after.len() == 32 && next.len() == 32,
        forall|l: int|
            #![trigger before[l]]
            0 <= l < 32 ==> address::placed(s, launch, p, &before[l], contexts[l], pre.threads[l]),
        forall|l: int|
            0 <= l < 32 ==> committed(
                &before[l],
                &after[l],
                bank[l]@,
                (#[trigger] next[l])@,
                image,
                l,
                KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans },
            ),
    ensures
        destinations(pre, d),
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        matrix_step(lines, contexts, range, pre, shared) == Some(out.physical),
        out.physical.reads == footprint(rows(pre, addr)),
        values::represents(next, out.physical.warp, out.values.packed, at),
        forall|l: int, i: int|
            0 <= l < 32 && 0 <= i < 4 ==> {
                let entry = #[trigger] next[l]@[d[i].id as int];
                &&& entry is Some
                &&& exchange::load_gather(image, trans, l, i, entry->Some_0)
            },
        forall|l: int|
            #![trigger after[l]]
            0 <= l < 32 ==> address::placed(
                s,
                launch,
                p,
                &after[l],
                contexts[l],
                out.physical.warp.threads[l],
            ),
        forall|l: int, id: u32|
            0 <= l < 32 && id < bank[l]@.len() && !destination(d, id)
                ==> #[trigger] next[l]@[id as int] == bank[l]@[id as int],
{
    hide(matrix_value_step);
    hide(matrix_step);
    let inst = KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: d, trans };
    assert(committed(&before[0], &after[0], bank[0]@, next[0]@, image, 0, inst));
    assert forall|l: int| 0 <= l < 32 implies {
        let n = #[trigger] pre.threads[l].r.len();
        &&& d[0].id < n && d[1].id < n && d[2].id < n && d[3].id < n
    } by {
        assert(committed(&before[l], &after[l], bank[l]@, next[l]@, image, l, inst));
    }
    lemma_readable(range, pre, addr, trans, shared, v, image, at);
    lemma_load_defined(lines, contexts, range, pre, shared, v, addr, d, trans);
    let out = matrix_value_step(lines, contexts, range, pre, shared, v)->Some_0;
    lemma_load_values(lines, contexts, range, pre, shared, v, out, addr, d, trans, 0, 0, 0);
    lemma_load_word(lines, contexts, range, pre, shared, out.physical, addr, d, trans, 0, 0);
    let w = out.physical.warp;
    assert forall|l: int| #![trigger after[l]] 0 <= l < 32 implies address::placed(
        s,
        launch,
        p,
        &after[l],
        contexts[l],
        w.threads[l],
    ) by {
        assert(committed(&before[l], &after[l], bank[l]@, next[l]@, image, l, inst));
        lemma_installed(
            s,
            launch,
            p,
            &before[l],
            &after[l],
            contexts[l],
            pre.threads[l],
            shared,
            rows(pre, addr),
            d,
            trans,
            l,
        );
        reveal(matrix_step);
    }
    assert forall|l: int| 0 <= l < 32 implies {
        let row = next[l]@;
        &&& row.len() == (#[trigger] w.threads[l]).r.len()
        &&& forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                w.threads[l],
                out.values.packed[l],
                id,
                row[id as int]->Some_0,
                at,
            )
    } by {
        lemma_lane_pairs(
            lines,
            contexts,
            range,
            pre,
            shared,
            v,
            out,
            addr,
            d,
            trans,
            bank,
            image,
            at,
            &before[l],
            &after[l],
            next[l]@,
            l,
        );
    }
    out
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;
    use verikernel_model::launch::{CoreSharedDecl, DimExpr, SharedElemKind, TargetArch};
    use verimath_check::numerics::affine;

    fn number(n: usize) -> Float {
        immediate((n as f32).to_bits()).unwrap()
    }

    #[test]
    fn repeated_rows_sparse_destinations_and_repeated_store_sources() {
        let mut rows: [[Float; 8]; 32] =
            std::array::from_fn(|p| std::array::from_fn(|j| number(8 * p + j)));
        rows[28] = rows[3];
        let regs = [253, 17, 0, 219].map(|id| Reg32 { id });
        for trans in [false, true] {
            let inst = KernelInst::LdMatrixX4B16 {
                addr_r: regs[0],
                dst_r4: regs,
                trans,
            };
            let mut bank = vec![vec![None; 254]; 32];
            for (lane, pairs) in bank.iter_mut().enumerate() {
                let mut tags = address::empty(254, 0, 0);
                pairs[1] = Some([number(511); 2]);
                assert!(load_lane(&mut tags, pairs, &rows, lane, &inst));
                assert!(affine::equivalent(
                    pairs[1].unwrap()[0].ideal,
                    number(511).ideal
                ));
                assert!(pairs[2].is_none());
            }
            let expected = if trans { [25, 233] } else { [204, 205] };
            for (x, n) in bank[6][219].unwrap().into_iter().zip(expected) {
                assert!(affine::equivalent(x.ideal, number(n).ideal));
            }
            let store = |vals_r4| KernelInst::StMatrixX4B16 {
                addr_r: Reg32 { id: 2 },
                vals_r4,
                trans,
            };
            let stored = store_rows(&bank, &store(regs)).unwrap();
            let repeated = store_rows(&bank, &store([regs[0]; 4])).unwrap();
            for (p, row) in rows.iter().enumerate() {
                for (j, x) in row.iter().enumerate() {
                    assert!(affine::equivalent(stored[p][j].ideal, x.ideal));
                    assert!(affine::equivalent(
                        repeated[p][j].ideal,
                        rows[p % 8][j].ideal
                    ));
                }
            }
            assert!(store_rows(&bank, &inst).is_none());
            assert!(store_rows(&bank[..31], &store(regs)).is_none());
            bank[31][219] = None;
            assert!(store_rows(&bank, &store(regs)).is_none());
            bank[31].truncate(253);
            assert!(store_rows(&bank, &store([regs[0]; 4])).is_none());
        }
    }

    #[test]
    fn rejected_lanes_preserve_both_banks_and_alias_clears_the_old_address() {
        let launch = CoreLaunch {
            entry_name: b"k".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [32, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 16,
            dynamic_smem_bytes: 0,
            max_smem_limit: 64,
            maxnreg: None,
            params: vec![],
            tensor_maps: vec![],
            shared_regions: vec![CoreSharedDecl {
                region_id: 7,
                name: b"row".to_vec(),
                align_bytes: 16,
                elem_bytes: 1,
                count: 16,
                is_extern: false,
                elem_kind: SharedElemKind::B8,
            }],
        };
        let rows = [[number(42); 8]; 32];
        let addr = Reg32 { id: 0 };
        let load = |ids: [u32; 4]| KernelInst::LdMatrixX4B16 {
            addr_r: addr,
            dst_r4: ids.map(|id| Reg32 { id }),
            trans: false,
        };
        let good = load([0, 1, 2, 3]);
        for (n_tags, n_pairs, inst, lane, count) in [
            (4, 4, &load([0, 1, 2, 1]), 0, 32),
            (4, 4, &load([0, 1, 2, u32::MAX]), 0, 32),
            (3, 4, &good, 0, 32),
            (4, 3, &good, 0, 32),
            (4, 4, &good, 32, 32),
            (4, 4, &good, 0, 31),
        ] {
            let mut tags = address::empty(n_tags, 0, 0);
            assert!(shared::install_base(&launch, &mut tags, addr, 7));
            let mut pairs = vec![None; n_pairs];
            assert!(!load_lane(
                &mut tags,
                &mut pairs,
                &rows[..count],
                lane,
                inst
            ));
            assert!(pairs.iter().all(Option::is_none));
            assert_eq!(shared::relative(&launch, &tags, addr, 1), Some((7, 0)));
        }
        let mut tags = address::empty(4, 0, 0);
        let mut pairs = vec![None; 4];
        assert!(shared::install_base(&launch, &mut tags, addr, 7));
        assert!(load_lane(&mut tags, &mut pairs, &rows, 31, &good));
        assert_eq!(shared::relative(&launch, &tags, addr, 1), None);
        for pair in pairs {
            for x in pair.unwrap() {
                assert!(affine::equivalent(x.ideal, number(42).ideal));
            }
        }
    }
}
