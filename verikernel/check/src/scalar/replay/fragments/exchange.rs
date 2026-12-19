//! Project successful x4 gathers through the reached physical and ideal transfer.
//! Both projections use the same byte address from the pre-instruction warp.
use super::*;
use crate::model_proofs::warp_matrix::matrix::*;
use crate::model_proofs::warp_matrix::values::*;
use crate::scalar::float::packed::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::warp::{matrix::values::*, rounds::*};
use verimath_check::numerics::affine::{self, Cell};
use verimath_model::analysis::Cut;

verus! {

pub open spec fn shared_cell(
    shared: Map<int, u16>,
    ideals: Map<int, Cut>,
    a: int,
    x: Float,
    at: spec_fn(Cell) -> real,
) -> bool {
    &&& shared.dom().contains(a)
    &&& ideals.dom().contains(a)
    &&& bf16_models(x, at, shared[a], ideals[a])
}

/// Successful `x4_store_row`, before any of the shared writes are committed.
pub open spec fn store_gather(
    bank: &[Vec<Option<[Float; 2]>>],
    src: [Reg32; 4],
    trans: bool,
    provider: int,
    row: [Float; 8],
) -> bool {
    &&& bank.len() == 32 && 0 <= provider < 32
    &&& forall|col: int|
        0 <= col < 8 ==> packed_at(
            bank,
            src@,
            matrix_slot(trans, provider, col),
            #[trigger] row[col],
        )
}

pub proof fn lemma_store(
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
    bank: &[Vec<Option<[Float; 2]>>],
    at: spec_fn(Cell) -> real,
    provider: int,
    row: [Float; 8],
    col: int,
)
    requires
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::StMatrixX4B16 { addr_r: addr, vals_r4: src, trans },
        }),
        values::represents(bank, pre, v.packed, at),
        store_gather(bank, src, trans, provider, row),
        0 <= col < 8,
    ensures
        ({
            let a = rows(pre, addr)[provider] + 2 * col;
            let (l, i, h) = matrix_slot(trans, provider, col);
            let word = spec_current_r(pre.threads[l], src[i]);
            &&& out.physical.writes.contains(a)
            &&& shared_cell(out.physical.shared, out.values.shared, a, row[col], at)
            &&& word is Ok && 0 <= word->Ok_0 <= u32::MAX
            &&& out.physical.shared[a] == bf16_half(word->Ok_0 as u32, h)
            &&& v.packed[l].get((src[i].id, h)) == Some(out.values.shared[a])
            &&& out.values.shared[a] == Cut::point(affine::eval(row[col].ideal, at))
        }),
{
    hide(matrix_value_step);
    hide(bf16_models);
    lemma_matrix_slot(trans, provider, col);
    let slot = matrix_slot(trans, provider, col);
    let (l, i, h) = slot;
    values::lemma_source(bank, pre, v.packed, at, src@, slot, row[col]);
    lemma_store_values(lines, contexts, range, pre, shared, v, out, addr, src, trans, l, i, h);
}

/// Rows are in address-provider order, not sorted by offset. Even repeated
/// physical rows must agree with both projections of the visible shared image.
pub open spec fn represents_rows(
    image: &[[Float; 8]],
    pre: WarpState,
    addr: Reg32,
    shared: Map<int, u16>,
    ideals: Map<int, Cut>,
    at: spec_fn(Cell) -> real,
) -> bool {
    &&& image.len() == 32
    &&& forall|p: int, col: int|
        0 <= p < 32 && 0 <= col < 8 ==> shared_cell(
            shared,
            ideals,
            rows(pre, addr)[p] + 2 * col,
            #[trigger] image[p][col],
            at,
        )
}

/// Successful `x4_load_pair` for a destination position, not a register ID.
pub open spec fn load_gather(
    image: &[[Float; 8]],
    trans: bool,
    lane: int,
    pos: int,
    x: [Float; 2],
) -> bool {
    &&& image.len() == 32 && 0 <= lane < 32 && 0 <= pos < 4
    &&& forall|h: int|
        0 <= h < 2 ==> {
            let (p, col) = matrix_coord(trans, lane, pos, h);
            &&& 0 <= p < 32 && 0 <= col < 8
            &&& #[trigger] x[h] == image[p][col]
        }
}

pub proof fn lemma_load(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    range: SharedRange,
    pre: WarpState,
    shared: Map<int, u16>,
    v: MatrixValues,
    out: ValueTransfer,
    addr: Reg32,
    dst: [Reg32; 4],
    trans: bool,
    image: &[[Float; 8]],
    at: spec_fn(Cell) -> real,
    lane: int,
    pos: int,
    x: [Float; 2],
)
    requires
        matrix_value_step(lines, contexts, range, pre, shared, v) == Some(out),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdMatrixX4B16 { addr_r: addr, dst_r4: dst, trans },
        }),
        represents_rows(image, pre, addr, shared, v.shared, at),
        load_gather(image, trans, lane, pos, x),
    ensures
        values::pair(out.physical.warp.threads[lane], out.values.packed[lane], dst[pos].id, x, at),
        forall|h: int|
            0 <= h < 2 ==> {
                let a = #[trigger] matrix_addr(rows(pre, addr), trans, lane, pos, h);
                let word = spec_current_r(out.physical.warp.threads[lane], dst[pos]);
                &&& out.physical.reads.contains(a)
                &&& word is Ok && bf16_half(word->Ok_0 as u32, h) == shared[a]
                &&& out.values.packed[lane].get((dst[pos].id, h)) == Some(v.shared[a])
            },
{
    hide(matrix_value_step);
    hide(bf16_models);
    let s = out.physical.warp.threads[lane];
    let id = dst[pos].id;
    let word = spec_current_r(s, dst[pos]);
    let view = out.values.packed[lane];
    lemma_load_values(lines, contexts, range, pre, shared, v, out, addr, dst, trans, lane, pos, 0);
    assert(id < s.r.len() && s.r[id as int] == Some(word->Ok_0));
    assert forall|h: int|
        #![trigger matrix_addr(rows(pre, addr), trans, lane, pos, h)]
        #![trigger x[h]]
        0 <= h < 2 implies {
        let a = matrix_addr(rows(pre, addr), trans, lane, pos, h);
        let k = (id, h);
        &&& out.physical.reads.contains(a)
        &&& bf16_half(word->Ok_0 as u32, h) == shared[a]
        &&& view.get(k) == Some(v.shared[a])
        &&& view.dom().contains(k)
        &&& bf16_models(x[h], at, bf16_half(word->Ok_0 as u32, h), view[k])
    } by {
        lemma_load_values(
            lines,
            contexts,
            range,
            pre,
            shared,
            v,
            out,
            addr,
            dst,
            trans,
            lane,
            pos,
            h,
        );
        let (p, col) = matrix_coord(trans, lane, pos, h);
        assert(x[h] == image[p][col]);
    }
}

} // verus!
