//! Full-warp transfer for one reached butterfly. The caller supplies the live
//! participants in lane order; this is not a scalar step or a convergence check.
use super::*;
use crate::model_proofs::warp::shuffle::*;
use verikernel_model::warp::{self, shuffle::*};

verus! {

spec fn operands(a: &State, dst: RegF32, src: RegF32) -> bool {
    &&& dst.id < a.bank@.len()
    &&& src.id < a.bank@.len()
    &&& a.bank@[src.id as int] is Some
}

spec fn written(a: &State, b: &State, dst: RegF32, value: Option<Float>) -> bool {
    &&& b.h_count == a.h_count
    &&& b.addr == a.addr
    &&& b.writes@ == a.writes@
    &&& b.values@ == a.values@
    &&& b.bank@ == a.bank@.update(dst.id as int, value)
}

pub(super) closed spec fn transfer(
    before: Seq<State>,
    after: Seq<State>,
    inst: KernelInst,
) -> bool {
    &&& before.len() == 32 && after.len() == 32
    &&& match inst {
        KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } => {
            &&& offset < 32 && clamp == 31 && membermask == u32::MAX
            &&& forall|l: int|
                #![trigger before[l]]
                0 <= l < 32 ==> operands(&before[l], dst_f, src_f)
            &&& forall|l: int|
                #![trigger after[l]]
                0 <= l < 32 ==> written(
                    &before[l],
                    &after[l],
                    dst_f,
                    before[shuffle_peer(l, offset)].bank@[src_f.id as int],
                )
        },
        _ => false,
    }
}

/// Snapshot only the source column. Even a late operand failure leaves the
/// entire warp untouched, and an in-place butterfly never reads a new value.
pub(super) fn exchange(lanes: &mut Vec<State>, inst: &KernelInst) -> (ok: bool)
    ensures
        ok ==> transfer(old(lanes)@, final(lanes)@, *inst),
        ok ==> final(lanes)@.len() == 32,
        !ok ==> final(lanes)@ == old(lanes)@,
{
    let KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, clamp, membermask } = inst else {
        return false;
    };
    if lanes.len() != 32 || *offset >= 32 || *clamp != 31 || *membermask != u32::MAX {
        return false;
    }
    let ghost before = lanes@;
    let mut sources = [None;32];
    let mut i = 0usize;
    while i < 32
        invariant
            i <= 32,
            lanes@ == before,
            before.len() == 32,
            forall|l: int|
                #![trigger before[l]]
                0 <= l < i ==> operands(&before[l], *dst_f, *src_f) && sources@[l]
                    == before[l].bank@[src_f.id as int],
        decreases 32 - i,
    {
        let bank = &lanes[i].bank;
        let value = registers::read(bank, *src_f);
        if value.is_none() || dst_f.id as usize >= bank.len() {
            return false;
        }
        sources[i] = value;
        i += 1;
    }
    i = 0;
    while i < 32
        invariant
            i <= 32,
            *offset < 32,
            lanes@.len() == 32,
            before.len() == 32,
            forall|l: int|
                #![trigger before[l]]
                0 <= l < 32 ==> operands(&before[l], *dst_f, *src_f) && sources@[l]
                    == before[l].bank@[src_f.id as int],
            forall|l: int| #![trigger lanes@[l]] i <= l < 32 ==> lanes@[l] == before[l],
            forall|l: int|
                #![trigger lanes@[l]]
                0 <= l < i ==> written(
                    &before[l],
                    &lanes@[l],
                    *dst_f,
                    before[shuffle_peer(l, *offset)].bank@[src_f.id as int],
                ),
        decreases 32 - i,
    {
        proof {
            lemma_shuffle_peer(i as int, *offset);
        }
        let peer = (i as u32 ^ *offset) as usize;
        lanes[i].bank.set(dst_f.id as usize, sources[peer]);
        i += 1;
    }
    true
}

/// Only the common fetch and well-formed warp are assumed. Operand readiness
/// and the concrete and ideal joint successors follow from the same snapshot.
pub(super) proof fn lemma_exchange(
    s: &OpSpec,
    inp: &InputState,
    before: Seq<State>,
    after: Seq<State>,
    inst: KernelInst,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: Seq<ThreadState>,
    ideals: Seq<IdealValues>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        transfer(before, after, inst),
        warp::warp_ready(lines, pre),
        lines[pre[0].pc as int] == (FlatPtxLine::Inst { inst }),
        contexts.len() == 32,
        ideals.len() == 32,
        traces.len() == 32,
        forall|l: int|
            #![trigger before[l]]
            0 <= l < 32 ==> before[l].represents(s, inp, contexts[l], pre[l], ideals[l], traces[l]),
    ensures
        shuffle_ready(lines, pre),
        shuffle_step(lines, pre) is Some,
        ideal_shuffle_step(lines, pre, ideals) is Some,
        forall|l: int| 0 <= l < 32 ==> (#[trigger] after[l]).addr == before[l].addr,
        ({
            let post = shuffle_step(lines, pre)->Some_0;
            let next = ideal_shuffle_step(lines, pre, ideals)->Some_0;
            &&& post.len() == 32 && next.len() == 32
            &&& forall|l: int|
                #![trigger after[l]]
                0 <= l < 32 ==> after[l].represents(
                    s,
                    inp,
                    contexts[l],
                    post[l],
                    next[l],
                    traces[l],
                )
        }),
{
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    hide(shuffle_ready);
    hide(coverage::tracking);
    hide(image::represented);
    hide(super::super::float::models);
    hide(ideal_reg);
    let (dst_f, src_f, offset) = match inst {
        KernelInst::ShflSyncBflyF32 { dst_f, src_f, offset, .. } => (dst_f, src_f, offset),
        _ => return,
    };
    assert forall|l: int| 0 <= l < 32 implies {
        &&& dst_f.id < #[trigger] pre[l].f.len()
        &&& spec_current_f(pre[l], src_f) is Ok
    } by {
        let bank = before[l].bank@;
        registers::lemma_read(
            bank,
            formula::old_at(s, inp),
            pre[l],
            ideals[l],
            src_f,
            bank[src_f.id as int]->Some_0,
        );
    }
    let post = lemma_shuffle_commit(lines, pre, dst_f, src_f, offset);
    let next = lemma_ideal_shuffle_commit(lines, pre, ideals);
    assert forall|l: int| #![trigger after[l]] 0 <= l < 32 implies after[l].represents(
        s,
        inp,
        contexts[l],
        post[l],
        next[l],
        traces[l],
    ) by {
        lemma_shuffle_lane(lines, pre, post, l);
        lemma_ideal_shuffle_lane(lines, pre, post, ideals, next, l);
        let peer = shuffle_peer(l, offset);
        let bank = before[peer].bank@;
        let f = bank[src_f.id as int]->Some_0;
        registers::lemma_read(bank, formula::old_at(s, inp), pre[peer], ideals[peer], src_f, f);
        registers::lemma_put(
            before[l].bank@,
            formula::old_at(s, inp),
            pre[l],
            ideals[l],
            post[l],
            next[l],
            dst_f,
            f,
            spec_current_f(pre[peer], src_f)->Ok_0,
        );
        address::lemma_frame(s, &before[l].addr, contexts[l], pre[l], post[l]);
        image::lemma_frame(
            s,
            inp,
            contexts[l],
            pre[l],
            ideals[l],
            post[l],
            next[l],
            before[l].writes@,
            before[l].values@,
        );
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::float::immediate;
    use verimath_check::numerics::affine;

    fn value(lane: usize) -> Float {
        immediate(0x3f800000 + lane as u32).unwrap()
    }

    fn lanes(n: usize) -> Vec<State> {
        (0..n)
            .map(|lane| State {
                h_count: 0,
                addr: address::empty(0, 0, 0),
                bank: vec![Some(value(lane)), None],
                writes: Vec::new(),
                values: Vec::new(),
            })
            .collect()
    }

    fn shuffle(dst: u32, src: u32, offset: u32, clamp: u32, membermask: u32) -> KernelInst {
        KernelInst::ShflSyncBflyF32 {
            dst_f: RegF32 { id: dst },
            src_f: RegF32 { id: src },
            offset,
            clamp,
            membermask,
        }
    }

    fn assert_source(slot: Option<Float>, lane: usize) {
        let f = slot.unwrap();
        assert!(affine::equivalent(f.ideal, value(lane).ideal));
        assert_eq!(f.error.m, 0);
    }

    #[test]
    fn every_peer_is_read_before_any_destination_is_overwritten() {
        for offset in [0, 1, 31] {
            for dst in [0, 1] {
                let mut warp = lanes(32);
                assert!(exchange(&mut warp, &shuffle(dst, 0, offset, 31, u32::MAX)));
                for (l, state) in warp.iter().enumerate() {
                    assert_source(state.bank[dst as usize], l ^ offset as usize);
                    if dst == 1 {
                        assert_source(state.bank[0], l);
                    } else {
                        assert!(state.bank[1].is_none());
                    }
                }
            }
        }
    }

    #[test]
    fn incomplete_warps_or_non_full_width_instructions_are_rejected() {
        for n in [0, 31, 33] {
            assert!(!exchange(&mut lanes(n), &shuffle(1, 0, 1, 31, u32::MAX)));
        }
        let mut warp = lanes(32);
        for inst in [
            shuffle(1, 0, 32, 31, u32::MAX),
            shuffle(1, 0, 1, 30, u32::MAX),
            shuffle(1, 0, 1, 31, u32::MAX - 1),
            shuffle(1, 2, 1, 31, u32::MAX),
            shuffle(2, 0, 1, 31, u32::MAX),
            KernelInst::MovF32 {
                dst_f: RegF32 { id: 1 },
                src_f32: F32Operand::Reg {
                    reg: RegF32 { id: 0 },
                },
            },
        ] {
            assert!(!exchange(&mut warp, &inst));
        }
        assert!(warp.iter().all(|a| a.bank[1].is_none()));
    }

    #[test]
    fn late_operand_failure_does_not_commit_earlier_lanes() {
        let mut warp = lanes(32);
        warp[31].bank[0] = None;
        assert!(!exchange(&mut warp, &shuffle(0, 0, 1, 31, u32::MAX)));
        for (l, state) in warp[..31].iter().enumerate() {
            assert_source(state.bank[0], l);
        }
        assert!(warp[31].bank[0].is_none());
        warp[31].bank = vec![Some(value(31))];
        assert!(!exchange(&mut warp, &shuffle(1, 0, 1, 31, u32::MAX)));
        assert!(warp[..31].iter().all(|a| a.bank[1].is_none()));
    }
}
