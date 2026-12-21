//! Cursor-only packet effects. The scheduler establishes participation; a
//! successful wait here does not itself establish any register release.
use super::{
    banks::Warp,
    fragments::{accumulator, values},
    witness::Invocation,
    *,
};
use verikernel_model::satisfaction::{
    grid::joint,
    grouped::{
        barrier::{warpgroup, Cta},
        publication::Issue,
        realization::{dispatch, packet, Live},
    },
};
use verikernel_model::warp::retirement as ordering;
use verimath_check::graph::formula::*;

verus! {

pub(super) open spec fn moved(a: &Warp, d: &Warp) -> bool {
    &&& a.lanes@.len() == 32 && a.pairs@.len() == 32
    &&& d.lanes@ == a.lanes@ && d.pairs@ == a.pairs@ && d.coords == a.coords
    &&& d.pc == a.pc + 1 && d.steps == a.steps + 1
}

pub(super) open spec fn transfer(src: &[Warp], dst: Seq<Warp>, op: KernelInst) -> bool {
    &&& match op {
        KernelInst::FenceProxyAsyncSharedCta => src.len() == 1,
        KernelInst::WgmmaFence
        | KernelInst::WgmmaCommitGroup
        | KernelInst::WgmmaWaitGroup { .. } => src.len() == 4 && ordering::valid_wait(op),
        _ => false,
    }
    &&& dst.len() == src.len()
    &&& forall|j: int| #![trigger dst[j]] 0 <= j < dst.len() ==> moved(&src@[j], &dst[j])
}

/// Check the entire window before moving even its first cursor.
pub(super) fn advance(ws: &mut [Warp], op: &KernelInst) -> (ok: bool)
    ensures
        ok ==> transfer(old(ws), final(ws)@, *op),
        !ok ==> final(ws)@ == old(ws)@,
{
    let n = match op {
        KernelInst::FenceProxyAsyncSharedCta => 1usize,
        KernelInst::WgmmaFence | KernelInst::WgmmaCommitGroup => 4,
        KernelInst::WgmmaWaitGroup { max_pending } if *max_pending <= WGMMA_MAX_PENDING => 4,
        _ => return false,
    };
    if ws.len() != n {
        return false;
    }
    let mut i = 0usize;
    while i < n
        invariant
            i <= n == ws.len(),
            ws@ == old(ws)@,
            forall|j: int|
                0 <= j < i ==> {
                    let w = #[trigger] ws@[j];
                    &&& w.lanes@.len() == 32 && w.pairs@.len() == 32
                    &&& w.pc < usize::MAX && w.steps < usize::MAX
                },
        decreases n - i,
    {
        let w = &ws[i];
        if w.lanes.len() != 32 || w.pairs.len() != 32 || w.pc == usize::MAX || w.steps
            == usize::MAX {
            return false;
        }
        i += 1;
    }
    let ghost src = ws@;
    i = 0;
    while i < n
        invariant
            i <= n == ws.len() == src.len(),
            forall|j: int|
                i <= j < n ==> {
                    let w = #[trigger] ws@[j];
                    &&& w == src[j]
                    &&& w.lanes@.len() == 32 && w.pairs@.len() == 32
                    &&& w.pc < usize::MAX && w.steps < usize::MAX
                },
            forall|j: int| #![trigger ws@[j]] 0 <= j < i ==> moved(&src[j], &ws@[j]),
        decreases n - i,
    {
        let w = &mut ws[i];
        w.pc += 1;
        w.steps += 1;
        i += 1;
    }
    true
}

proof fn lemma_member(
    k: &Prepared,
    b: Cta,
    x: Invocation,
    z: Live,
    g: int,
    y: Live,
    h: int,
    a: &Warp,
    d: &Warp,
)
    requires
        packet::service(&k.launch, x.place, b, x.requests, z, g) == Some(y),
        !ordering::issue(packet::fetched(b, z.xs[g])),
        0 <= h < z.xs.len(),
        g <= h < g + warpgroup::width(b, z.xs, g),
        a.ready(
            &k.contract,
            &x.inp,
            &k.launch,
            x.place,
            joint::members(b.contexts, h),
            z.xs[h].group.warp,
            z.views[h],
        ),
        moved(a, d),
    ensures
        d.ready(
            &k.contract,
            &x.inp,
            &k.launch,
            x.place,
            joint::members(b.contexts, h),
            y.xs[h].group.warp,
            y.views[h],
        ),
{
    hide(packet::service);
    hide(spec_state_well_formed);
    hide(State::represents);
    hide(address::placed);
    hide(registers::represented);
    hide(image::represented);
    hide(coverage::tracking);
    hide(values::represents);
    hide(values::pair);
    let pre = z.xs[h].group.warp;
    let post = y.xs[h].group.warp;
    let contexts = joint::members(b.contexts, h);
    let inp = &x.inp;
    crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
        &k.launch,
        x.place,
        b,
        x.requests,
        z,
        g,
        y,
        h,
        0,
    );
    assert forall|i: int|
        #![trigger d.lanes@[i]]
        #![trigger post.threads[i]]
        #![trigger d.coords@[i]]
        0 <= i < 32 implies {
        let lane = d.lanes@[i];
        let t = post.threads[i];
        &&& d.coords@[i] == contexts[i].coords
        &&& d.pc == t.pc
        &&& spec_state_well_formed(t)
        &&& lane.represents(&k.contract, inp, contexts[i], t, post.ideals[i], post.traces[i])
        &&& address::placed(&k.contract, &k.launch, x.place, &lane.addr, contexts[i], t)
    } by {
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
            &k.launch,
            x.place,
            b,
            x.requests,
            z,
            g,
            y,
            h,
            i,
        );
        reveal(State::represents);
        let lane = a.lanes@[i];
        let s = pre.threads[i];
        let t = post.threads[i];
        let v = pre.ideals[i];
        address::lemma_frame(&k.contract, &lane.addr, contexts[i], s, t);
        registers::lemma_frame(lane.bank@, old_at(&k.contract, inp), s, v, t, v);
        image::lemma_frame(&k.contract, inp, contexts[i], s, v, t, v, lane.writes@, lane.values@);
    }
    assert forall|bank: &[Vec<Option<[Float; 2]>>]| #[trigger]
        bank@ == d.pairs@ implies values::represents(
        bank,
        post,
        y.views[h],
        old_at(&k.contract, inp),
    ) by {
        reveal(values::represents);
        assert(values::represents(bank, pre, z.views[h], old_at(&k.contract, inp)));
        assert forall|i: int| 0 <= i < 32 implies {
            let row = bank[i]@;
            &&& row.len() == (#[trigger] post.threads[i]).r.len()
            &&& forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some ==> values::pair(
                    post.threads[i],
                    y.views[h][i],
                    id,
                    row[id as int]->Some_0,
                    old_at(&k.contract, inp),
                )
        } by {
            let row = bank[i]@;
            crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
                &k.launch,
                x.place,
                b,
                x.requests,
                z,
                g,
                y,
                h,
                i,
            );
            assert(post.threads[i].r == pre.threads[i].r);
            assert forall|id: u32|
                id < row.len() && (#[trigger] row[id as int]) is Some implies values::pair(
                post.threads[i],
                y.views[h][i],
                id,
                row[id as int]->Some_0,
                old_at(&k.contract, inp),
            ) by {
                accumulator::lemma_pair_frame(
                    pre.threads[i],
                    post.threads[i],
                    z.views[h][i],
                    id,
                    row[id as int]->Some_0,
                    old_at(&k.contract, inp),
                );
            }
        }
    }
}

pub(super) proof fn lemma_step(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    z: Live,
    g: int,
    src: &[Warp],
    dst: Seq<Warp>,
    op: KernelInst,
) -> (y: Live)
    requires
        service::fresh(z),
        witness::projected(k, c, x, ws, z),
        ({
            let b = x.block(k, c);
            &&& packet::handles(b, g, z.xs[g])
            &&& packet::bound(&k.launch, x.place, b, z, g)
            &&& warpgroup::ready(b, z.xs, g)
            &&& op == packet::fetched(b, z.xs[g])
            &&& src@ == super::packet::window(ws, g, warpgroup::width(b, z.xs, g) as int)
        }),
        transfer(src, dst, op),
    ensures
        dispatch::apply(&k.launch, x.place, x.block(k, c), x.requests, z, g) == Some(y),
        service::fresh(y),
        y.seen == z.seen && y.views == z.views && y.xs.len() == z.xs.len(),
        src.len() == warpgroup::width(x.block(k, c), z.xs, g) == dst.len(),
        0 <= g && g + dst.len() <= ws.len(),
        witness::projected(k, c, x, super::packet::replaced(ws, g, dst), y),
        forall|h: int|
            0 <= h < ws.len() ==> {
                let t = #[trigger] y.xs[h];
                &&& t.visits == z.xs[h].visits && t.group.status == z.xs[h].group.status
                &&& if g <= h < g + dst.len() {
                    &&& t.group.round == z.xs[h].group.round + 1
                    &&& t.group.round == dst[h - g].steps
                } else {
                    t == z.xs[h]
                }
            },
{
    hide(packet::service);
    hide(packet::handles);
    hide(packet::bound);
    hide(packet::control);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(Warp::ready);
    hide(Invocation::block);
    let b = x.block(k, c);
    let l = &k.launch;
    crate::model_proofs::satisfaction_realization::packet::lemma_control(
        l,
        x.place,
        b,
        x.requests,
        z,
        g,
    );
    let y = packet::control(b, z, g);
    crate::model_proofs::satisfaction_realization::packet_frame::lemma_selection(
        l,
        x.place,
        b,
        x.requests,
        z,
        g,
        y,
    );
    crate::model_proofs::satisfaction_realization::packet_frame::lemma_event(
        l,
        x.place,
        b,
        x.requests,
        z,
        g,
        y,
    );
    crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
        l,
        x.place,
        b,
        x.requests,
        z,
        g,
        y,
        g,
        0,
    );
    let n = dst.len();
    let next = ws.take(g) + dst + ws.skip(g + n);
    assert(next.len() == ws.len());
    assert forall|h: int| 0 <= h < ws.len() implies {
        let t = #[trigger] y.xs[h];
        let d = next[h];
        &&& t.visits == z.xs[h].visits && t.group.status == z.xs[h].group.status
        &&& if g <= h < g + n {
            &&& t.group.round == z.xs[h].group.round + 1
            &&& t.group.round == dst[h - g].steps
        } else {
            t == z.xs[h]
        }
        &&& d.steps == t.group.round
        &&& d.ready(
            &k.contract,
            &x.inp,
            l,
            x.place,
            joint::members(b.contexts, h),
            t.group.warp,
            y.views[h],
        )
    } by {
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
            l,
            x.place,
            b,
            x.requests,
            z,
            g,
            y,
            h,
            0,
        );
        if g <= h < g + n {
            assert(next[h] == dst[h - g]);
            assert(src@[h - g] == ws[h]);
            lemma_member(k, b, x, z, g, y, h, &ws[h], &dst[h - g]);
        } else {
            assert(next[h] == ws[h]);
        }
    }
    assert forall|i: Issue| #[trigger] y.seen.dom().contains(i) implies 0 <= i.0 < y.xs.len() && i.1
        < y.xs[i.0].group.round by {
        assert(i.1 < z.xs[i.0].group.round);
    }
    y
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{
        prepare,
        tests::{inputs, program},
    };
    use verikernel_format::{
        launch::freeze_launch, operator::freeze_spec, program::freeze_program,
    };
    use verikernel_model::{ir::KernelInst::*, launch::TargetArch};

    fn group() -> Vec<Warp> {
        let (s, mut l) = inputs(TargetArch::Sm90a);
        l.block[0] = 128;
        // Only initialize real replay banks here. Control fetch is the caller's job.
        let p = program(vec![LoadParamU64 {
            dst_rd: Reg64 { id: 0 },
            param_id: 1,
        }]);
        let k = prepare(
            &freeze_spec(&s).unwrap(),
            &freeze_program(&p).unwrap(),
            &freeze_launch(&l).unwrap(),
        )
        .unwrap();
        (0..4).map(|i| Warp::new(&k, i).unwrap()).collect()
    }

    #[test]
    fn proxy_moves_one_member_collectives_move_all() {
        let mut ws = group();
        ws[2].steps = 9;
        assert!(advance(&mut ws[2..3], &FenceProxyAsyncSharedCta));
        assert_eq!((ws[2].pc, ws[2].steps), (1, 10));
        for i in [0, 1, 3] {
            assert_eq!((ws[i].pc, ws[i].steps), (0, 0));
            assert!(advance(&mut ws[i..=i], &FenceProxyAsyncSharedCta));
        }
        assert!(advance(&mut ws, &WgmmaFence));
        assert!(advance(&mut ws, &WgmmaCommitGroup));
        for max_pending in 0..=7 {
            assert!(advance(&mut ws, &WgmmaWaitGroup { max_pending }));
        }
        for (i, w) in ws.iter().enumerate() {
            assert_eq!(w.pc, 11);
            assert_eq!(w.steps, if i == 2 { 20 } else { 11 });
        }
    }

    #[test]
    fn rejects_wrong_width_invalid_wait_issue_and_barrier() {
        let mut ws = group();
        assert!(!advance(&mut ws, &FenceProxyAsyncSharedCta));
        assert!(!advance(&mut ws[..3], &WgmmaFence));
        assert!(!advance(&mut ws[..1], &WgmmaCommitGroup));
        assert!(!advance(&mut ws[..1], &WgmmaWaitGroup { max_pending: 0 }));
        assert!(!advance(&mut ws, &WgmmaWaitGroup { max_pending: 8 }));
        assert!(!advance(&mut ws, &BarSync));
        let issue = WgmmaMmaAsyncSsBf16 {
            d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        };
        assert!(!advance(&mut ws, &issue));
        assert!(ws.iter().all(|w| w.pc == 0 && w.steps == 0));
    }

    #[test]
    fn late_overflow_or_short_bank_does_not_advance_prefix() {
        let mut ws = group();
        ws[3].steps = usize::MAX;
        assert!(!advance(&mut ws, &WgmmaFence));
        ws[3].steps = 0;
        ws[3].pc = usize::MAX;
        assert!(!advance(&mut ws, &WgmmaFence));
        ws[3].pc = 0;
        ws[3].pairs.pop();
        assert!(!advance(&mut ws, &WgmmaFence));
        assert!(ws.iter().all(|w| w.pc == 0 && w.steps == 0));
    }
}
