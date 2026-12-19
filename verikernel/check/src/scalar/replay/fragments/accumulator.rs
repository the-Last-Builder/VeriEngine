//! One MMA reads the immutable packed warp and only the issuing lane's old F
//! bank. Stage its four results before changing any potentially aliased C.
use super::{contraction, mma_cell, values};
use crate::model_proofs::fragments::core::*;
use crate::model_proofs::warp::core::*;
use crate::scalar::{float::*, registers};
use verikernel_model::fragments::*;
use verikernel_model::hardware::tensor::Bf16Dot;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::TargetArch;
use verikernel_model::operational::*;
use verikernel_model::warp::{
    rounds::{words::Packed, *},
    *,
};
use verimath_check::numerics::affine::Cell;
use vstd::prelude::*;

verus! {

spec fn live(row: Seq<Option<[Float; 2]>>, regs: Seq<Reg32>) -> bool {
    forall|i: int|
        0 <= i < regs.len() ==> {
            let id = (#[trigger] regs[i]).id;
            &&& id < row.len()
            &&& row[id as int] is Some
        }
}

// The cells computed by this lane need not read its own B registers.
fn initialized(row: &[Option<[Float; 2]>], regs: &[Reg32]) -> (ok: bool)
    ensures
        ok ==> live(row@, regs@),
{
    let mut i = 0;
    while i < regs.len()
        invariant
            i <= regs.len(),
            forall|j: int|
                0 <= j < i ==> {
                    let id = (#[trigger] regs@[j]).id;
                    &&& id < row.len()
                    &&& row[id as int] is Some
                },
        decreases regs.len() - i,
    {
        let id = regs[i].id as usize;
        if id >= row.len() || row[id].is_none() {
            return false;
        }
        i += 1;
    }
    true
}

fn destinations(d: &[RegF32; 4], len: usize) -> (ok: bool)
    ensures
        ok ==> d@.no_duplicates(),
        ok ==> forall|i: int| 0 <= i < 4 ==> (#[trigger] d[i]).id < len,
{
    let [a, b, c, e] = d;
    (a.id as usize) < len && (b.id as usize) < len && (c.id as usize) < len && (e.id as usize) < len
        && a.id != b.id && a.id != c.id && a.id != e.id && b.id != c.id && b.id != e.id && c.id
        != e.id
}

spec fn cell(
    arch: TargetArch,
    inst: KernelInst,
    bank: &[Vec<Option<[Float; 2]>>],
    lane: int,
    i: int,
    before: Seq<Option<Float>>,
    out: Option<Float>,
) -> bool {
    let c = inst->MmaSyncBf16M16N8K16_c_f4[i].id;
    let (row, col) = cd_coord(lane, i);
    &&& c < before.len() && before[c as int] is Some && out is Some
    &&& contraction::gathered(
        arch,
        bank,
        inst->MmaSyncBf16M16N8K16_a_r4@,
        inst->MmaSyncBf16M16N8K16_b_r2@,
        row,
        col,
        before[c as int]->Some_0,
        out->Some_0,
    )
}

pub closed spec fn transfer(
    arch: TargetArch,
    inst: KernelInst,
    bank: &[Vec<Option<[Float; 2]>>],
    lane: int,
    before: Seq<Option<Float>>,
    after: Seq<Option<Float>>,
) -> bool {
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    &&& inst is MmaSyncBf16M16N8K16
    &&& bank.len() == 32 && 0 <= lane < 32
    &&& live(bank[lane]@, inst->MmaSyncBf16M16N8K16_a_r4@)
    &&& live(bank[lane]@, inst->MmaSyncBf16M16N8K16_b_r2@)
    &&& d@.no_duplicates() && before.len() == after.len()
    &&& forall|i: int|
        0 <= i < 4 ==> {
            let id = (#[trigger] d[i]).id;
            &&& id < before.len()
            &&& cell(arch, inst, bank, lane, i, before, after[id as int])
        }
    &&& forall|id: int|
        0 <= id < before.len() && (forall|i: int| 0 <= i < 4 ==> id != #[trigger] d[i].id)
            ==> #[trigger] after[id] == before[id]
}

/// A false return leaves this lane untouched, including on a late dot failure.
pub fn mma_lane(
    arch: TargetArch,
    inst: &KernelInst,
    bank: &[Vec<Option<[Float; 2]>>],
    lane: usize,
    f: &mut Vec<Option<Float>>,
) -> (ok: bool)
    ensures
        ok ==> transfer(arch, *inst, bank, lane as int, old(f)@, final(f)@),
        !ok ==> final(f)@ == old(f)@,
{
    let KernelInst::MmaSyncBf16M16N8K16 { d_f4, a_r4, b_r2, c_f4 } = inst else {
        return false;
    };
    if bank.len() != 32 || lane >= 32 || !destinations(d_f4, f.len()) {
        return false;
    }
    let row = bank[lane].as_slice();
    if !initialized(row, a_r4.as_slice()) || !initialized(row, b_r2.as_slice()) {
        return false;
    }
    let mut results = [None;4];
    let mut i = 0;
    while i < 4
        invariant
            i <= 4,
            *inst == (KernelInst::MmaSyncBf16M16N8K16 {
                d_f4: *d_f4,
                a_r4: *a_r4,
                b_r2: *b_r2,
                c_f4: *c_f4,
            }),
            forall|j: int|
                0 <= j < i ==> cell(arch, *inst, bank, lane as int, j, f@, #[trigger] results[j]),
        decreases 4 - i,
    {
        let Some(c) = registers::read(f, c_f4[i]) else {
            return false;
        };
        let Some(out) = mma_cell(arch, bank, lane, i, a_r4, b_r2, c) else {
            return false;
        };
        results[i] = Some(out);
        i += 1;
    }
    f.set(d_f4[0].id as usize, results[0]);
    f.set(d_f4[1].id as usize, results[1]);
    f.set(d_f4[2].id as usize, results[2]);
    f.set(d_f4[3].id as usize, results[3]);
    true
}

/// The two sequences are ghost projections of the lane-local F banks. All
/// successful calls must use the same packed snapshot and fetched instruction.
pub open spec fn warp_transfer(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Packed>,
    original: spec_fn(Cell) -> real,
    bank: &[Vec<Option<[Float; 2]>>],
    before: Seq<Seq<Option<Float>>>,
    after: Seq<Seq<Option<Float>>>,
) -> bool {
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    &&& participants(contexts) && at_mma(lines, pre.threads)
    &&& values::represents(bank, pre, packed, original)
    &&& before.len() == 32 && after.len() == 32
    &&& forall|l: int|
        0 <= l < 32 ==> {
            &&& registers::represented(
                #[trigger] before[l],
                original,
                pre.threads[l],
                pre.ideals[l],
            )
            &&& transfer(contexts[0].target_arch, inst, bank, l, before[l], after[l])
        }
}

proof fn lemma_pair(
    pre: WarpState,
    packed: Seq<Packed>,
    original: spec_fn(Cell) -> real,
    bank: &[Vec<Option<[Float; 2]>>],
    l: int,
    regs: Seq<Reg32>,
    i: int,
)
    requires
        values::represents(bank, pre, packed, original),
        0 <= l < 32,
        live(bank[l]@, regs),
        0 <= i < regs.len(),
    ensures
        readable(r_bank(pre.threads), l, regs[i].id),
        product::packed_pair(packed[l], regs[i].id),
{
    let x = bank[l]@[regs[i].id as int]->Some_0;
    values::lemma_source(bank, pre, packed, original, regs, (l, i, 0), x[0]);
    values::lemma_source(bank, pre, packed, original, regs, (l, i, 1), x[1]);
}

proof fn lemma_inputs(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Packed>,
    original: spec_fn(Cell) -> real,
    bank: &[Vec<Option<[Float; 2]>>],
    before: Seq<Seq<Option<Float>>>,
    after: Seq<Seq<Option<Float>>>,
)
    requires
        warp_transfer(lines, contexts, pre, packed, original, bank, before, after),
    ensures
        ({
            let inst = lines[pre.threads[0].pc as int]->Inst_inst;
            &&& mma_operands(inst, r_bank(pre.threads), f_bank(pre.threads))
            &&& product::ideal_inputs(inst, pre, packed)
        }),
{
    hide(contraction::gathered);
    hide(ideal_reg);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let a = inst->MmaSyncBf16M16N8K16_a_r4;
    let b = inst->MmaSyncBf16M16N8K16_b_r2;
    let c = inst->MmaSyncBf16M16N8K16_c_f4;
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    let r = r_bank(pre.threads);
    let f = f_bank(pre.threads);
    assert(transfer(contexts[0].target_arch, inst, bank, 0, before[0], after[0]));
    assert forall|l: int, i: int|
        #![trigger readable(r, l, a[i].id)]
        #![trigger readable(r, l, b[i].id)]
        #![trigger readable(f, l, c[i].id)]
        #![trigger product::packed_pair(packed[l], a[i].id)]
        #![trigger product::packed_pair(packed[l], b[i].id)]
        #![trigger ideal_reg(pre.threads[l], pre.ideals[l], c[i])]
        0 <= l < 32 && 0 <= i < 4 implies {
        &&& readable(r, l, a[i].id) && product::packed_pair(packed[l], a[i].id)
        &&& i < 2 ==> readable(r, l, b[i].id) && product::packed_pair(packed[l], b[i].id)
        &&& readable(f, l, c[i].id) && d[i].id < f[l].len()
        &&& ideal_reg(pre.threads[l], pre.ideals[l], c[i]) is Some
    } by {
        lemma_pair(pre, packed, original, bank, l, a@, i);
        if i < 2 {
            lemma_pair(pre, packed, original, bank, l, b@, i);
        }
        assert(d[i].id < before[l].len());
        let x = before[l][c[i].id as int]->Some_0;
        registers::lemma_read(before[l], original, pre.threads[l], pre.ideals[l], c[i], x);
        assert(pre.threads[l].pc == pre.threads[0].pc);
        let word = spec_current_f(pre.threads[l], c[i])->Ok_0;
        lemma_word(pre.threads[l].f, c[i].id as int, word as u32);
    }
}

/// Establish headroom for every actual dot before asking the model for a step.
pub proof fn lemma_progress(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Packed>,
    original: spec_fn(Cell) -> real,
    bank: &[Vec<Option<[Float; 2]>>],
    before: Seq<Seq<Option<Float>>>,
    after: Seq<Seq<Option<Float>>>,
) -> (post: WarpState)
    requires
        warp_transfer(lines, contexts, pre, packed, original, bank, before, after),
    ensures
        product::ready(lines, contexts, pre, packed),
        product::round(lines, contexts, pre, packed, post, packed),
        !mma_step(lines, contexts[0], pre.threads, MmaStep::Unsupported),
{
    hide(Bf16Dot::has_headroom);
    hide(Bf16Dot::permits);
    hide(models);
    hide(ideal_reg);
    hide(mma_dot);
    hide(mma_step);
    hide(contraction::gathered);
    lemma_inputs(lines, contexts, pre, packed, original, bank, before, after);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let arch = contexts[0].target_arch;
    let r = r_bank(pre.threads);
    let f = f_bank(pre.threads);
    assert forall|row: int, col: int| 0 <= row < 16 && 0 <= col < 8 implies (#[trigger] mma_dot(
        inst,
        r,
        f,
        row,
        col,
    )).has_headroom(arch) by {
        lemma_fragment_coverage(row, col, 0);
        let (l, i) = cd_slot(row, col);
        let c = inst->MmaSyncBf16M16N8K16_c_f4[i];
        let d = inst->MmaSyncBf16M16N8K16_d_f4[i];
        let x = before[l][c.id as int]->Some_0;
        let y = after[l][d.id as int]->Some_0;
        registers::lemma_read(before[l], original, pre.threads[l], pre.ideals[l], c, x);
        contraction::lemma_cell(arch, inst, pre, packed, bank, original, row, col, x, y);
    }
    crate::model_proofs::warp::product::lemma_progress(lines, contexts, pre, packed)
}

// An MMA changes neither a packed register nor its two ideal projections.
pub(in crate::scalar::replay) proof fn lemma_pair_frame(
    s: ThreadState,
    t: ThreadState,
    v: Packed,
    id: u32,
    x: [Float; 2],
    at: spec_fn(Cell) -> real,
)
    requires
        s.r == t.r,
        values::pair(s, v, id, x, at),
    ensures
        values::pair(t, v, id, x, at),
{
    hide(packed::bf16_models);
    let n = t.r[id as int]->Some_0;
    assert(id < t.r.len() && t.r[id as int] == Some(n) && 0 <= n <= u32::MAX);
    // Domain membership alone does not mention the half that triggers pair.
    assert forall|h: int| 0 <= h < 2 implies #[trigger] v.dom().contains((id, h)) by {
        assert(packed::bf16_models(x[h], at, bf16_half(n as u32, h), v[(id, h)]));
    }
    assert forall|h: int| 0 <= h < 2 implies packed::bf16_models(
        #[trigger] x[h],
        at,
        bf16_half(n as u32, h),
        v[(id, h)],
    ) by {
        assert(s.r[id as int] == Some(n));
    }
}

/// Project the same computed banks onto an arbitrary physical response, not
/// just the witness of progress. Non-destinations keep both bits and overrides.
pub proof fn lemma_round(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    packed: Seq<Packed>,
    original: spec_fn(Cell) -> real,
    bank: &[Vec<Option<[Float; 2]>>],
    before: Seq<Seq<Option<Float>>>,
    after: Seq<Seq<Option<Float>>>,
    post: WarpState,
    views: Seq<Packed>,
)
    requires
        warp_transfer(lines, contexts, pre, packed, original, bank, before, after),
        product::round(lines, contexts, pre, packed, post, views),
    ensures
        values::represents(bank, post, views, original),
        forall|l: int|
            0 <= l < 32 ==> registers::represented(
                #[trigger] after[l],
                original,
                post.threads[l],
                post.ideals[l],
            ),
{
    hide(models);
    hide(ideal_f32);
    hide(values::pair);
    hide(product::ideal_commit);
    hide(mma_step);
    hide(contraction::gathered);
    let inst = lines[pre.threads[0].pc as int]->Inst_inst;
    let d = inst->MmaSyncBf16M16N8K16_d_f4;
    assert forall|l: int| #![trigger post.threads[l]] #![trigger after[l]] 0 <= l < 32 implies {
        let row = bank[l]@;
        &&& row.len() == post.threads[l].r.len()
        &&& forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                post.threads[l],
                views[l],
                id,
                row[id as int]->Some_0,
                original,
            )
        &&& registers::represented(after[l], original, post.threads[l], post.ideals[l])
    } by {
        crate::model_proofs::warp::product::lemma_frame(
            lines,
            contexts,
            pre,
            packed,
            post,
            views,
            l,
        );
        let row = bank[l]@;
        assert forall|id: u32|
            id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
            post.threads[l],
            views[l],
            id,
            row[id as int]->Some_0,
            original,
        ) by {
            lemma_pair_frame(
                pre.threads[l],
                post.threads[l],
                packed[l],
                id,
                row[id as int]->Some_0,
                original,
            );
        }
        assert(pre.threads[l].pc == pre.threads[0].pc);
        assert forall|id: u32| id < after[l].len() implies match #[trigger] after[l][id as int] {
            None => post.threads[l].f[id as int] == None,
            Some(y) => values::operand(post, l, RegF32 { id }, y, original),
        } by {
            if exists|i: int| 0 <= i < 4 && id == #[trigger] d[i].id {
                let i = choose|i: int| 0 <= i < 4 && id == #[trigger] d[i].id;
                lemma_lane_coverage(l, i, 0);
                let (row, col) = cd_coord(l, i);
                let c = inst->MmaSyncBf16M16N8K16_c_f4[i];
                let x = before[l][c.id as int]->Some_0;
                let y = after[l][id as int]->Some_0;
                registers::lemma_read(before[l], original, pre.threads[l], pre.ideals[l], c, x);
                contraction::lemma_round(
                    lines,
                    contexts,
                    pre,
                    packed,
                    post,
                    views,
                    bank,
                    original,
                    row,
                    col,
                    x,
                    y,
                );
            } else {
                assert(after[l][id as int] == before[l][id as int]);
                assert(post.threads[l].f[id as int] == pre.threads[l].f[id as int]);
                assert(post.ideals[l].regs.get(id) == pre.ideals[l].regs.get(id));
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;
    use verimath_check::numerics::affine;

    fn number(x: f32) -> Float {
        immediate(x.to_bits()).unwrap()
    }

    fn mma(d: [u32; 4], c: [u32; 4]) -> KernelInst {
        KernelInst::MmaSyncBf16M16N8K16 {
            d_f4: d.map(|id| RegF32 { id }),
            a_r4: [Reg32 { id: 0 }; 4],
            b_r2: [Reg32 { id: 1 }; 2],
            c_f4: c.map(|id| RegF32 { id }),
        }
    }

    fn pairs() -> Vec<Vec<Option<[Float; 2]>>> {
        vec![vec![Some([number(1.0); 2]), Some([number(2.0); 2])]; 32]
    }

    fn accumulators() -> Vec<Option<Float>> {
        vec![
            Some(number(7.0)),
            Some(number(11.0)),
            None,
            Some(number(13.0)),
            None,
            None,
        ]
    }

    const D: [u32; 4] = [0, 2, 1, 4];
    const C: [u32; 4] = [3, 0, 3, 1];

    #[test]
    fn overlapping_accumulators_read_old_values() {
        let mut f = accumulators();
        assert!(mma_lane(TargetArch::Sm90a, &mma(D, C), &pairs(), 6, &mut f));
        for (id, expected) in [45.0, 45.0, 39.0, 13.0, 43.0].into_iter().enumerate() {
            assert!(affine::equivalent(
                f[id].unwrap().ideal,
                number(expected).ideal
            ));
        }
        assert!(f[5].is_none());
    }

    fn rejected(
        inst: &KernelInst,
        bank: &[Vec<Option<[Float; 2]>>],
        lane: usize,
        mut f: Vec<Option<Float>>,
    ) {
        let old = f.clone();
        assert!(!mma_lane(TargetArch::Sm120a, inst, bank, lane, &mut f));
        assert_eq!(old.len(), f.len());
        for (x, y) in old.into_iter().zip(f) {
            match (x, y) {
                (Some(x), Some(y)) => {
                    assert!(affine::equivalent(x.ideal, y.ideal));
                    assert_eq!((x.error, x.bound), (y.error, y.bound));
                }
                (x, y) => assert!(x.is_none() && y.is_none()),
            }
        }
    }

    #[test]
    fn invalid_operands_never_commit_a_prefix() {
        let mut bank = pairs();
        for inst in [
            KernelInst::BarSync,
            mma([0, 2, 1, 0], C),
            mma([0, 2, 1, 6], C),
            mma(D, [3, 0, 3, u32::MAX]),
            mma(D, [3, 0, 3, 2]),
        ] {
            rejected(&inst, &bank, 6, accumulators());
        }
        let inst = mma(D, C);
        rejected(&inst, &bank, 32, accumulators());
        rejected(&inst, &bank[..31], 6, accumulators());
        // Lane 6 computes columns 4 and 5; its B is consumed by other lanes.
        bank[6][1] = None;
        rejected(&inst, &bank, 6, accumulators());
        bank[6].truncate(1);
        rejected(&inst, &bank, 6, accumulators());
    }

    #[test]
    fn fourth_dot_failure_preserves_every_register() {
        let mut f = accumulators();
        f[1] = Some(number(f32::MAX));
        rejected(&mma(D, C), &pairs(), 6, f);
    }
}
