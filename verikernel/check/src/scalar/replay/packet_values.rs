//! Connect one SS or RS transfer to the selected four physical warps. The
//! descriptor sees the old banks and a single released shared image.
use super::{
    banks::Warp,
    fragments::shared::{events, Key, Line},
    group_inputs::*,
    operand_rows::Rows,
    witness::*,
    *,
};
use verikernel_model::launch::placement;
use verikernel_model::satisfaction::{
    grid::joint,
    grouped::{
        barrier::{self, warpgroup},
        publication::*,
        realization::{self, dispatch, packet, Live},
    },
};
use verikernel_model::warp::{
    descriptor::{issue, operands},
    retirement,
};
use verimath_check::graph::formula::*;

verus! {

/// Group-local ranks 0..128 retain the CTA's original lane contexts, even
/// when the selected group does not start at warp zero.
proof fn lemma_window(k: &Prepared, c: int, x: Invocation, ws: Seq<Warp>, z: Live, g: int)
    requires
        projected(k, c, x, ws, z),
        0 <= g && g + 4 <= z.xs.len(),
        x.block(k, c).contexts.len() == 32 * z.xs.len(),
    ensures
        ({
            let b = x.block(k, c);
            let contexts = b.contexts.subrange(32 * g, 32 * g + 128);
            &&& forall|j: int|
                0 <= j < 4 ==> #[trigger] contexts.subrange(32 * j, 32 * j + 32) == joint::members(
                    b.contexts,
                    g + j,
                )
            &&& banks_at(
                &k.contract,
                &k.launch,
                x.place,
                &x.inp,
                contexts,
                ws.subrange(g, g + 4),
                packet::image(z, g),
            )
        }),
{
    hide(Warp::ready);
    hide(Invocation::block);
    hide(bits);
    hide(ideals);
    let b = x.block(k, c);
    let contexts = b.contexts.subrange(32 * g, 32 * g + 128);
    let src = ws.subrange(g, g + 4);
    let image = packet::image(z, g);
    assert forall|j: int| 0 <= j < 4 implies #[trigger] contexts.subrange(32 * j, 32 * j + 32)
        == joint::members(b.contexts, g + j) by {
        assert(contexts.subrange(32 * j, 32 * j + 32) =~= joint::members(b.contexts, g + j));
    }
    assert forall|j: int| 0 <= j < 4 implies (#[trigger] src[j]).ready(
        &k.contract,
        &x.inp,
        &k.launch,
        x.place,
        contexts.subrange(32 * j, 32 * j + 32),
        image.warps[j],
        image.packed[j],
    ) by {
        assert(src[j] == ws[g + j]);
    }
}

pub(super) proof fn lemma_step(
    k: &Prepared,
    c: int,
    x: Invocation,
    ws: Seq<Warp>,
    z: Live,
    g: int,
    op: KernelInst,
    src: &[Warp],
    dst: Seq<Warp>,
    before: Map<Key, Line>,
    after: Map<Key, Line>,
    epoch: usize,
    r: &Rows,
) -> (y: Live)
    requires
        x.valid(k),
        service::fresh(z),
        projected(k, c, x, ws, z),
        ({
            let b = x.block(k, c);
            &&& warpgroup::ready(b, z.xs, g)
            &&& packet::handles(b, g, z.xs[g]) && packet::bound(&k.launch, x.place, b, z, g)
            &&& op == packet::fetched(b, z.xs[g]) && retirement::issue(op)
        }),
        z.xs[g].visits.len() == epoch,
        events::represents(&k.launch, x.place, before, z.seen, epoch, old_at(&k.contract, &x.inp)),
        src@ == super::packet::window(ws, g, 4),
        group_issue::transfer(&k.launch, op, src, dst, before, after, epoch, r),
        forall|j: int|
            0 <= j < 4 ==> (#[trigger] dst[j]).steps == src[j].steps + 1 && dst[j].pc == src[j].pc
                + 1,
    ensures
        dispatch::apply(&k.launch, x.place, x.block(k, c), x.requests, z, g) == Some(y),
        warpgroup::width(x.block(k, c), z.xs, g) == 4,
        service::fresh(y),
        projected(k, c, x, super::packet::replaced(ws, g, dst), y),
        r.exact(&k.launch, x.place, issue::snapshot(packet::image(z, g)), op),
        events::represents(&k.launch, x.place, after, y.seen, epoch, old_at(&k.contract, &x.inp)),
        y.seen == z.seen.insert(
            (g, z.xs[g].group.round),
            packet::access(&k.launch, x.place, z, g, op),
        ),
        bits(y.seen, epoch as nat) == bits(z.seen, epoch as nat),
        ideals(y.seen, epoch as nat) == ideals(z.seen, epoch as nat),
        y.xs.len() == z.xs.len() && y.views == z.views,
        forall|h: int|
            0 <= h < z.xs.len() ==> {
                let t = #[trigger] y.xs[h];
                &&& t.visits == z.xs[h].visits && t.group.status == z.xs[h].group.status
                &&& if g <= h < g + 4 {
                    t.group.round == z.xs[h].group.round + 1 && t.group.round == dst[h - g].steps
                } else {
                    t == z.xs[h]
                }
            },
{
    hide(Invocation::block);
    hide(Invocation::valid);
    hide(Warp::ready);
    hide(barrier::at_work);
    hide(barrier::released);
    hide(placement::admissible);
    hide(realization::service);
    hide(dispatch::member);
    hide(packet::service);
    hide(packet::banks::request);
    hide(issue::response);
    hide(issue::snapshot);
    hide(operands::footprint);
    hide(Rows::exact);
    hide(events::represents);
    hide(separated);
    hide(clear);
    hide(bits);
    hide(ideals);
    let l = &k.launch;
    let b = x.block(k, c);
    let p = x.place;
    let q = x.requests;
    let i = (g, z.xs[g].group.round);
    assert(warpgroup::together(b, g, z.xs[g]));
    assert(!z.seen.dom().contains(i));
    lemma_window(k, c, x, ws, z, g);
    let contexts = b.contexts.subrange(32 * g, 32 * g + 128);
    let reply = group_issue::lemma_transfer(
        &k.contract,
        l,
        p,
        &x.inp,
        contexts,
        packet::image(z, g),
        op,
        src,
        dst,
        before,
        after,
        epoch,
        r,
        z.seen,
        i,
        packet::banks::request(z, g, op, q),
    );
    crate::model_proofs::satisfaction_realization::packet::lemma_issue(l, p, b, q, z, g, reply);
    let y = packet::advance(z, g, reply.warps, Some(packet::access(l, p, z, g, op)));
    assert(separated(z.seen)) by {
        reveal(events::represents);
    }
    crate::model_proofs::satisfaction_realization::dispatch::lemma_frame(l, p, b, q, z, g, y);
    assert(service::fresh(y));
    let updated = ws.take(g) + dst + ws.skip(g + 4);
    assert forall|h: int|
        #![trigger updated[h]]
        #![trigger y.xs[h]]
        0 <= h < updated.len() implies {
        let a = updated[h];
        let t = y.xs[h];
        &&& t.visits == z.xs[h].visits && t.group.status == z.xs[h].group.status
        &&& if g <= h < g + 4 {
            t.group.round == z.xs[h].group.round + 1 && t.group.round == dst[h - g].steps
        } else {
            t == z.xs[h]
        }
        &&& a.steps == t.group.round
        &&& a.ready(
            &k.contract,
            &x.inp,
            l,
            p,
            joint::members(b.contexts, h),
            t.group.warp,
            y.views[h],
        )
    } by {
        crate::model_proofs::satisfaction_realization::packet_frame::lemma_frame(
            l,
            p,
            b,
            q,
            z,
            g,
            y,
            h,
            0,
        );
        if g <= h < g + 4 {
            let j = h - g;
            assert(updated[h] == dst[j]);
            assert(src[j] == ws[h]);
            assert(contexts.subrange(32 * j, 32 * j + 32) == joint::members(b.contexts, h));
            assert(reply.packed[j] == y.views[h]);
        } else {
            assert(updated[h] == ws[h]);
        }
    }
    y
}

} // verus!
