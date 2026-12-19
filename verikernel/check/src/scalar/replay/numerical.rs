//! One reached warp's packed conversion or accumulation. The numerical
//! envelope is computed once, independently of the physical reply selected.
use super::*;
use fragments::{accumulator, conversion, values};
use verikernel_model::hardware::scalar::packed;
use verikernel_model::launch::{placement::Placement, TargetArch};
use verikernel_model::satisfaction::grouped::work::{choices, Reply};
use verikernel_model::warp::{
    self, product,
    rounds::{words::Packed, *},
};
use verimath_check::graph::formula::*;

verus! {

spec fn converted(
    arch: TargetArch,
    inst: KernelInst,
    a: &State,
    b: &State,
    row: Seq<Option<[Float; 2]>>,
    next: Seq<Option<[Float; 2]>>,
) -> bool {
    &&& b.h_count == a.h_count
    &&& b.bank@ == a.bank@ && b.writes@ == a.writes@ && b.values@ == a.values@
    &&& conversion::cast_write(arch, inst, a.bank@, &a.addr, &b.addr, row, next)
}

spec fn accumulated(
    arch: TargetArch,
    inst: KernelInst,
    a: &State,
    b: &State,
    bank: &[Vec<Option<[Float; 2]>>],
    i: int,
) -> bool {
    &&& b.h_count == a.h_count
    &&& b.addr == a.addr && b.writes@ == a.writes@ && b.values@ == a.values@
    &&& accumulator::transfer(arch, inst, bank, i, a.bank@, b.bank@)
}

pub(super) closed spec fn transfer(
    arch: TargetArch,
    before: Seq<State>,
    after: Seq<State>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    inst: KernelInst,
) -> bool {
    &&& before.len() == 32 && after.len() == 32 && bank.len() == 32 && next.len() == 32
    &&& match inst {
        KernelInst::CvtRnBf16x2F32 { .. } => forall|i: int|
            #![trigger after[i]]
            0 <= i < 32 ==> converted(arch, inst, &before[i], &after[i], bank[i]@, next[i]@),
        KernelInst::MmaSyncBf16M16N8K16 { .. } => {
            &&& next == bank
            &&& forall|i: int|
                #![trigger after[i]]
                0 <= i < 32 ==> accumulated(arch, inst, &before[i], &after[i], bank, i)
        },
        _ => false,
    }
}

/// Conversion reads only local F values. MMA reads the immutable packed warp
/// and the lane's own old C, so neither needs a second warp bank. Discard the
/// partial replay on refusal.
pub(super) fn advance(
    arch: TargetArch,
    lanes: &mut Vec<State>,
    pairs: &mut Vec<Vec<Option<[Float; 2]>>>,
    inst: &KernelInst,
) -> (ok: bool)
    ensures
        ok ==> final(lanes)@.len() == 32 && final(pairs)@.len() == 32,
        ok ==> forall|bank: &[Vec<Option<[Float; 2]>>], next: &[Vec<Option<[Float; 2]>>]|
            #![trigger bank@, next@]
            bank@ == old(pairs)@ && next@ == final(pairs)@ ==> transfer(
                arch,
                old(lanes)@,
                final(lanes)@,
                bank,
                next,
                *inst,
            ),
{
    if lanes.len() != 32 || pairs.len() != 32 {
        return false;
    }
    let ghost before = lanes@;
    let ghost rows = pairs@;
    let mut i = 0usize;
    match inst {
        KernelInst::CvtRnBf16x2F32 { .. } => {
            while i < 32
                invariant
                    i <= 32,
                    before.len() == 32 && lanes.len() == 32,
                    rows.len() == 32 && pairs.len() == 32,
                    forall|l: int| #![trigger lanes@[l]] i <= l < 32 ==> lanes@[l] == before[l],
                    forall|l: int| #![trigger pairs@[l]] i <= l < 32 ==> pairs@[l] == rows[l],
                    forall|l: int|
                        #![trigger lanes@[l]]
                        0 <= l < i ==> converted(
                            arch,
                            *inst,
                            &before[l],
                            &lanes@[l],
                            rows[l]@,
                            pairs@[l]@,
                        ),
                decreases 32 - i,
            {
                let lane = &mut lanes[i];
                if !conversion::cast_lane(arch, inst, &lane.bank, &mut lane.addr, &mut pairs[i]) {
                    return false;
                }
                i += 1;
            }
        },
        KernelInst::MmaSyncBf16M16N8K16 { .. } => {
            let bank = pairs.as_slice();
            while i < 32
                invariant
                    i <= 32,
                    before.len() == 32 && lanes.len() == 32,
                    forall|l: int| #![trigger lanes@[l]] i <= l < 32 ==> lanes@[l] == before[l],
                    forall|l: int|
                        #![trigger lanes@[l]]
                        0 <= l < i ==> accumulated(arch, *inst, &before[l], &lanes@[l], bank, l),
                decreases 32 - i,
            {
                if !accumulator::mma_lane(arch, inst, bank, i, &mut lanes[i].bank) {
                    return false;
                }
                i += 1;
            }
            assert forall|other: &[Vec<Option<[Float; 2]>>]| #[trigger] other@ == rows implies other
                == bank by {
                assert(other =~= bank);
            }
        },
        _ => return false,
    }
    true
}

/// The same replay covers every placement and result request, including an
/// unavailable request for which the model supplies another allowed reply.
pub(super) proof fn lemma_step(
    s: &OpSpec,
    launch: &CoreLaunch,
    p: Placement,
    inp: &InputState,
    before: Seq<State>,
    after: Seq<State>,
    bank: &[Vec<Option<[Float; 2]>>],
    next: &[Vec<Option<[Float; 2]>>],
    inst: KernelInst,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    views: Seq<Packed>,
    want: choices::Request,
) -> (reply: Reply)
    requires
        transfer(launch.target_arch, before, after, bank, next, inst),
        participants(contexts),
        contexts[0].target_arch == launch.target_arch,
        warp::warp_ready(lines, pre.threads),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst { inst }),
        values::represents(bank, pre, views, old_at(s, inp)),
        forall|i: int|
            #![trigger before[i]]
            0 <= i < 32 ==> {
                &&& before[i].represents(
                    s,
                    inp,
                    contexts[i],
                    pre.threads[i],
                    pre.ideals[i],
                    pre.traces[i],
                )
                &&& address::placed(s, launch, p, &before[i].addr, contexts[i], pre.threads[i])
            },
    ensures
        choices::resolve(lines, contexts, pre, views, want) == Some(reply),
        reply.event is None,
        full(reply.warp),
        reply.warp.traces == pre.traces,
        after.len() == 32 && next.len() == 32,
        values::represents(next, reply.warp, reply.packed, old_at(s, inp)),
        forall|i: int|
            #![trigger after[i]]
            #![trigger reply.warp.threads[i]]
            0 <= i < 32 ==> {
                let t = reply.warp.threads[i];
                &&& spec_state_well_formed(t) && t.pc == pre.threads[0].pc + 1
                &&& address::placed(s, launch, p, &after[i].addr, contexts[i], t)
                &&& after[i].represents(
                    s,
                    inp,
                    contexts[i],
                    t,
                    reply.warp.ideals[i],
                    reply.warp.traces[i],
                )
            },
{
    hide(choices::resolve);
    hide(packed::ready);
    hide(packed::step);
    hide(product::ready);
    hide(product::ideal_inputs);
    hide(product::ideal_commit);
    hide(warp::mma_step);
    hide(spec_state_well_formed);
    hide(coverage::tracking);
    hide(image::represented);
    hide(registers::represented);
    hide(conversion::cast_write);
    let f = Seq::new(32, |i: int| before[i].bank@);
    let out = Seq::new(32, |i: int| after[i].bank@);
    let reply = choices::resolve(lines, contexts, pre, views, want)->Some_0;
    let post = reply.warp;
    match inst {
        KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
            let addr = Seq::new(32, |i: int| before[i].addr);
            let updated = Seq::new(32, |i: int| after[i].addr);
            assert(conversion::transfer(
                s,
                launch,
                p,
                inp,
                contexts,
                pre,
                views,
                inst,
                f,
                addr,
                updated,
                bank,
                next,
            ));
            conversion::lemma_progress(
                s,
                launch,
                p,
                inp,
                lines,
                contexts,
                pre,
                views,
                dst_r,
                hi_f,
                lo_f,
                f,
                addr,
                updated,
                bank,
                next,
            );
            crate::model_proofs::satisfaction_grouped::work_choices::lemma_progress(
                lines,
                contexts,
                pre,
                views,
                want,
            );
            conversion::lemma_step(
                s,
                launch,
                p,
                inp,
                lines,
                contexts,
                pre,
                views,
                dst_r,
                hi_f,
                lo_f,
                f,
                addr,
                updated,
                bank,
                next,
                post,
                reply.packed,
            );
        },
        KernelInst::MmaSyncBf16M16N8K16 { .. } => {
            assert(accumulator::warp_transfer(
                lines,
                contexts,
                pre,
                views,
                old_at(s, inp),
                bank,
                f,
                out,
            ));
            accumulator::lemma_progress(lines, contexts, pre, views, old_at(s, inp), bank, f, out);
            crate::model_proofs::satisfaction_grouped::work_choices::lemma_progress(
                lines,
                contexts,
                pre,
                views,
                want,
            );
            accumulator::lemma_round(
                lines,
                contexts,
                pre,
                views,
                old_at(s, inp),
                bank,
                f,
                out,
                post,
                reply.packed,
            );
        },
        _ => {},
    }
    assert forall|i: int| #![trigger after[i]] #![trigger post.threads[i]] 0 <= i < 32 implies {
        let t = post.threads[i];
        &&& spec_state_well_formed(t) && t.pc == pre.threads[0].pc + 1
        &&& address::placed(s, launch, p, &after[i].addr, contexts[i], t)
        &&& after[i].represents(s, inp, contexts[i], t, post.ideals[i], post.traces[i])
    } by {
        let a = pre.threads[i];
        let b = post.threads[i];
        assert(a.pc == pre.threads[0].pc);
        match inst {
            KernelInst::CvtRnBf16x2F32 { dst_r, hi_f, lo_f } => {
                crate::model_proofs::hardware_packed::lemma_lane(
                    lines,
                    contexts,
                    pre,
                    views,
                    dst_r,
                    hi_f,
                    lo_f,
                    post,
                    reply.packed,
                    i,
                );
            },
            _ => {
                crate::model_proofs::warp::product::lemma_frame(
                    lines,
                    contexts,
                    pre,
                    views,
                    post,
                    reply.packed,
                    i,
                );
                assert(out[i] == after[i].bank@);
                address::lemma_frame(s, &before[i].addr, contexts[i], a, b);
            },
        }
        image::lemma_frame(
            s,
            inp,
            contexts[i],
            a,
            pre.ideals[i],
            b,
            post.ideals[i],
            before[i].writes@,
            before[i].values@,
        );
    }
    reply
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;
    use verimath_check::numerics::affine;

    fn number(n: usize) -> Float {
        immediate((n as f32).to_bits()).unwrap()
    }

    fn lanes() -> Vec<State> {
        (0..32)
            .map(|i| State {
                h_count: 0,
                addr: address::empty(2, 0, 0),
                bank: [i / 4 + 1, 3, 2, i / 4 + 5]
                    .map(|n| Some(number(n)))
                    .to_vec(),
                writes: Vec::new(),
                values: Vec::new(),
            })
            .collect()
    }

    fn cast(id: u32) -> KernelInst {
        KernelInst::CvtRnBf16x2F32 {
            dst_r: Reg32 { id },
            hi_f: RegF32 { id: 2 * id + 1 },
            lo_f: RegF32 { id: 2 * id },
        }
    }

    fn mma() -> KernelInst {
        KernelInst::MmaSyncBf16M16N8K16 {
            d_f4: [0, 1, 2, 3].map(|id| RegF32 { id }),
            a_r4: [Reg32 { id: 0 }; 4],
            b_r2: [Reg32 { id: 1 }; 2],
            c_f4: [3, 2, 1, 0].map(|id| RegF32 { id }),
        }
    }

    #[test]
    fn gathered_halves_and_aliased_accumulators_use_the_old_warp() {
        let mut lanes = lanes();
        let mut pairs = vec![vec![None; 2]; 32];
        let arch = TargetArch::Sm90a;
        for id in 0..2 {
            assert!(advance(arch, &mut lanes, &mut pairs, &cast(id)));
        }
        assert!(advance(arch, &mut lanes, &mut pairs, &mma()));
        for (i, lane) in lanes.iter().enumerate() {
            let row = i / 4;
            for (slot, old_c) in [row + 5, 2, 3, row + 1].into_iter().enumerate() {
                let col = 2 * (i % 4) + slot % 2;
                let expected = old_c + 8 * ((row + 1) * 2 + 3 * (col + 5));
                let result = lane.bank[slot].unwrap();
                assert!(affine::equivalent(result.ideal, number(expected).ideal));
                assert!(result.error.m > 0);
            }
            for (id, expected) in [[row + 1, 3], [2, row + 5]].into_iter().enumerate() {
                let halves = pairs[i][id].unwrap();
                for (half, n) in halves.into_iter().zip(expected) {
                    assert!(affine::equivalent(half.ideal, number(n).ideal));
                }
            }
        }
    }

    #[test]
    fn missing_last_lane_source_refuses_the_warp() {
        let arch = TargetArch::Sm120a;
        let mut incomplete = lanes();
        let mut pairs = vec![vec![None; 2]; 32];
        incomplete[31].bank[1] = None;
        assert!(!advance(arch, &mut incomplete, &mut pairs, &cast(0)));

        let mut lanes = lanes();
        let mut pairs = vec![vec![None; 2]; 32];
        for id in 0..2 {
            assert!(advance(arch, &mut lanes, &mut pairs, &cast(id)));
        }
        lanes[31].bank[0] = None;
        assert!(!advance(arch, &mut lanes, &mut pairs, &mma()));
    }
}
