//! Install a staged group in thread-major, D-operand order. This only updates
//! replay banks and cursors; the caller binds the values and justifies release.
use super::{banks::Warp, registers, Float, State};
use crate::scalar::tensor::warpgroup::Fragments;
use verikernel_format::emit;
use verikernel_model::ir::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn frame(a: &State, b: &State, d: Seq<RegF32>) -> bool {
    &&& b.h_count == a.h_count
    &&& b.addr == a.addr
    &&& b.writes@ == a.writes@ && b.values@ == a.values@
    &&& b.bank@.len() == a.bank@.len()
    &&& forall|id: int|
        0 <= id < a.bank@.len() && (forall|s: int| 0 <= s < d.len() ==> id != #[trigger] d[s].id)
            ==> #[trigger] b.bank@[id] == a.bank@[id]
}

pub(super) open spec fn lane(
    a: &State,
    b: &State,
    d: Seq<RegF32>,
    values: Seq<Float>,
    thread: int,
) -> bool {
    &&& frame(a, b, d)
    &&& forall|s: int|
        0 <= s < d.len() ==> {
            let id = (#[trigger] d[s]).id;
            let i = thread * d.len() + s;
            &&& id < b.bank@.len() && 0 <= i < values.len()
            &&& b.bank@[id as int] == Some(values[i])
        }
}

pub(super) open spec fn warp(
    a: &Warp,
    b: &Warp,
    d: Seq<RegF32>,
    values: Seq<Float>,
    w: int,
) -> bool {
    &&& a.lanes@.len() == 32 && b.lanes@.len() == 32
    &&& a.pairs@.len() == 32 && b.pairs@ == a.pairs@
    &&& b.coords == a.coords
    &&& b.pc == a.pc + 1 && b.steps == a.steps + 1
    &&& forall|l: int|
        #![trigger b.lanes@[l]]
        0 <= l < 32 ==> lane(&a.lanes@[l], &b.lanes@[l], d, values, 32 * w + l)
}

pub(super) open spec fn installed(
    before: Seq<Warp>,
    after: Seq<Warp>,
    destinations: Seq<RegF32>,
    values: Seq<Float>,
) -> bool {
    &&& before.len() == 4 && after.len() == 4
    &&& spec_wgmma_bf16_width(2 * destinations.len() as int)
    &&& destinations.no_duplicates()
    &&& values.len() == 128 * destinations.len()
    &&& forall|w: int|
        #![trigger after[w]]
        0 <= w < 4 ==> warp(&before[w], &after[w], destinations, values, w)
}

pub(super) proof fn lemma_slot(
    before: Seq<Warp>,
    after: Seq<Warp>,
    d: Seq<RegF32>,
    values: Seq<Float>,
    thread: int,
    slot: int,
)
    requires
        installed(before, after, d, values),
        0 <= thread < 128,
        0 <= slot < d.len(),
    ensures
        ({
            let a = before[thread / 32];
            let b = after[thread / 32];
            let l = thread % 32;
            let id = d[slot].id;
            let i = thread * d.len() + slot;
            &&& b.coords == a.coords && b.pairs@ == a.pairs@
            &&& b.pc == a.pc + 1 && b.steps == a.steps + 1
            &&& frame(&a.lanes@[l], &b.lanes@[l], d)
            &&& id < b.lanes@[l].bank@.len() && 0 <= i < values.len()
            &&& b.lanes@[l].bank@[id as int] == Some(values[i])
        }),
{
    assert(thread == 32 * (thread / 32) + thread % 32);
}

/// Decode supplies distinct D registers. Do not repeat its quadratic scan.
/// On failure the caller must discard the group, including any written prefix.
pub(super) fn install(warps: &mut [Warp], f: &Fragments, values: &[Float]) -> (ok: bool)
    ensures
        ok && f.destinations().no_duplicates() ==> installed(
            old(warps)@,
            final(warps)@,
            f.destinations(),
            values@,
        ),
{
    let d = f.d_regs();
    let slots = d.len();
    if warps.len() != 4 || slots > 128 || !emit::wgmma_bf16_shape(2 * slots as u32, slots)
        || values.len() != 128 * slots {
        return false;
    }
    let ghost before = warps@;
    let mut w = 0usize;
    while w < 4
        invariant
            w <= 4,
            before.len() == 4,
            warps.len() == 4,
            slots == d.len(),
            slots <= 128,
            values.len() == 128 * slots,
            forall|j: int| w <= j < 4 ==> #[trigger] warps@[j] == before[j],
            d@.no_duplicates() ==> forall|j: int|
                #![trigger warps@[j]]
                0 <= j < w ==> warp(&before[j], &warps@[j], d@, values@, j),
        decreases 4 - w,
    {
        let cur = &mut warps[w];
        if cur.lanes.len() != 32 || cur.pairs.len() != 32 || cur.pc == usize::MAX || cur.steps
            == usize::MAX {
            return false;
        }
        let lanes = &mut cur.lanes;
        let ghost original = lanes@;
        let mut l = 0usize;
        while l < 32
            invariant
                w < 4,
                l <= 32,
                lanes.len() == 32,
                original.len() == 32,
                slots == d.len(),
                slots <= 128,
                values.len() == 128 * slots,
                forall|j: int| l <= j < 32 ==> #[trigger] lanes@[j] == original[j],
                d@.no_duplicates() ==> forall|j: int|
                    #![trigger lanes@[j]]
                    0 <= j < l ==> lane(&original[j], &lanes@[j], d@, values@, 32 * w + j),
            decreases 32 - l,
        {
            let thread = 32 * w + l;
            proof {
                lemma_mul_inequality(0, thread as int, slots as int);
                lemma_mul_inequality(thread as int + 1, 128, slots as int);
                lemma_mul_is_distributive_add_other_way(slots as int, thread as int, 1);
            }
            let base = thread * slots;
            let bank = &mut lanes[l].bank;
            let ghost old_bank = bank@;
            let mut s = 0usize;
            while s < slots
                invariant
                    s <= slots == d.len(),
                    base + slots <= values.len(),
                    bank@.len() == old_bank.len(),
                    d@.no_duplicates() ==> forall|j: int|
                        0 <= j < s ==> {
                            let id = (#[trigger] d@[j]).id;
                            &&& id < bank@.len()
                            &&& bank@[id as int] == Some(values@[base + j])
                        },
                    forall|id: int|
                        0 <= id < old_bank.len() && (forall|j: int|
                            0 <= j < slots ==> id != #[trigger] d@[j].id) ==> #[trigger] bank@[id]
                            == old_bank[id],
                decreases slots - s,
            {
                if !registers::put(bank, d[s], values[base + s]) {
                    return false;
                }
                s += 1;
            }
            l += 1;
        }
        cur.pc += 1;
        cur.steps += 1;
        w += 1;
    }
    true
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        float::input,
        replay::coordinates,
        tensor::warpgroup::decode,
        tests::{inputs, program},
    };
    use verikernel_model::ir::{KernelInst, Reg64};
    use verikernel_model::launch::TargetArch;
    use verimath_check::numerics::affine::Cell;

    fn mma(slots: u32) -> KernelInst {
        KernelInst::WgmmaMmaAsyncSsBf16 {
            d_regs: (1..=slots)
                .rev()
                .map(|id| RegF32 { id })
                .collect::<Vec<_>>()
                .into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 2 * slots,
            scale_d: true,
            trans_a: false,
            trans_b: false,
        }
    }

    fn group(inst: &KernelInst, count: usize) -> (Fragments<'_>, Vec<Warp>) {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 384;
        let mut p = program(vec![]);
        p.reg_f_count = 130;
        let f = decode(&p, &l, 1, inst).unwrap();
        let mut warps = Vec::new();
        for w in 0..count {
            let coords =
                std::array::from_fn(|i| coordinates(&l, (128 + 32 * w + i) as u64).unwrap());
            let lanes = coords
                .iter()
                .map(|&c| State::new(&s, &p, &l, c).unwrap())
                .collect();
            warps.push(Warp {
                lanes,
                coords,
                pairs: vec![vec![None]; 32],
                pc: 7 + w,
                steps: 21 + w,
            });
        }
        (f, warps)
    }

    fn cell(buffer: u32, index: usize) -> Cell {
        Cell {
            buffer,
            index: index as u32,
        }
    }

    #[test]
    fn reversed_destinations_span_all_threads_without_touching_unrelated_results() {
        let inst = mma(128);
        let (f, mut warps) = group(&inst, 4);
        let values: Vec<_> = (0..128 * 128).map(|i| input(cell(0, i), None)).collect();
        for (w, warp) in warps.iter_mut().enumerate() {
            for (l, lane) in warp.lanes.iter_mut().enumerate() {
                let old = cell(1, 32 * w + l);
                let x = input(old, None);
                lane.bank[0] = Some(x);
                lane.bank[1] = Some(x);
                lane.writes.push(old);
                lane.values.push(x);
                warp.pairs[l][0] = Some([x; 2]);
            }
        }
        assert!(install(&mut warps, &f, &values));
        for (w, warp) in warps.iter().enumerate() {
            assert_eq!((warp.pc, warp.steps), (8 + w, 22 + w));
            for (l, lane) in warp.lanes.iter().enumerate() {
                let thread = 32 * w + l;
                let old = cell(1, thread);
                assert_eq!(warp.coords[l].tid_x, 128 + thread as u32);
                assert_eq!(warp.pairs[l][0].unwrap()[1].ideal.variable, Some(old));
                assert_eq!(lane.writes, [old]);
                assert_eq!(lane.values[0].ideal.variable, Some(old));
                assert_eq!(lane.bank[0].unwrap().ideal.variable, Some(old));
                assert!(lane.bank[129].is_none());
                for slot in 0..128 {
                    assert_eq!(
                        lane.bank[128 - slot].unwrap().ideal.variable,
                        Some(cell(0, 128 * thread + slot))
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_inexact_group_and_staging_lengths() {
        let inst = mma(4);
        let values = vec![input(cell(0, 0), None); 513];
        for (count, len) in [(3, 512), (5, 512), (4, 511), (4, 513)] {
            let (f, mut warps) = group(&inst, count);
            assert!(!install(&mut warps, &f, &values[..len]));
        }
    }

    #[test]
    fn rejects_malformed_last_warp_or_counter_overflow() {
        let inst = mma(4);
        let values = vec![input(cell(0, 0), None); 512];
        let (f, mut warps) = group(&inst, 4);
        warps[3].pc = usize::MAX - 1;
        warps[3].steps = usize::MAX - 1;
        assert!(install(&mut warps, &f, &values));
        assert_eq!((warps[3].pc, warps[3].steps), (usize::MAX, usize::MAX));

        let cases: [fn(&mut Warp); 5] = [
            |w| {
                w.lanes.pop();
            },
            |w| {
                w.pairs.pop();
            },
            |w| w.lanes[31].bank.truncate(4),
            |w| w.pc = usize::MAX,
            |w| w.steps = usize::MAX,
        ];
        for damage in cases {
            let (f, mut warps) = group(&inst, 4);
            damage(&mut warps[3]);
            assert!(!install(&mut warps, &f, &values));
        }
    }
}
