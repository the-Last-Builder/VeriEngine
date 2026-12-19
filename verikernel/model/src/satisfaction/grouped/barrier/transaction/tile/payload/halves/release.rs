//! Link the fetched, fully paid first request to original input storage.
//! As for `operation::lemma_release`, replay supplies the actual histories.
//! The additional pre-issue history starts at CTA input and must include all
//! competing global writes, including same-value and still-pending writes.
use super::*;
use crate::satisfaction::grouped::barrier::transaction::{
    operation::{self, Fetch},
    phase::credit::{
        self,
        history::{
            self,
            generation::{self, Projection},
            Step,
        },
    },
    publication,
};
use lifetime::Access as Event;
use verimath_model::analysis::Cut;

verus! {

pub open spec fn preserved(q: Request, events: Seq<Event>, images: Seq<Images>) -> bool {
    &&& lifetime::continuous(events, images)
    &&& forall|j: int, b: int|
        0 <= j < events.len() && touched(q, false).contains(b) ==> !#[trigger] lifetime::claims(
            events[j],
            false,
            true,
            b,
        )
}

proof fn lemma_preserved(q: Request, inp: &InputState, events: Seq<Event>, images: Seq<Images>)
    requires
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        initialized(q, inp, images[0].global),
        preserved(q, events, images),
    ensures
        initialized(q, inp, images[events.len() as int].global),
        touched(q, false).subset_of(images[events.len() as int].global.dom()),
{
    hide(touched);
    hide(lifetime::claims);
    hide(lifetime::continuous);
    let last = events.len() as int;
    let m = images[last].global;
    assert forall|a: int| #[trigger] touched(q, false).contains(a) implies {
        &&& m.dom().contains(a)
        &&& m.get(a) == images[0].global.get(a)
    } by {
        let i = lemma_access(q, false, a);
        let b = q.allocation.base + 2 * offset(q.shape, position(q, i));
        assert(inside(q.shape, position(q, i)) && (a == b || a == b + 1));
        assert(images[0].global.dom().contains(a));
        lifetime::lemma_untouched(events, images, last, false, a);
    }
    assert forall|i: int| 0 <= i < q.count() && inside(q.shape, #[trigger] position(q, i)) implies {
        let p = position(q, i);
        let b = q.allocation.base + 2 * offset(q.shape, p);
        let bytes = element::bytes(Storage::Bf16, old_bits(inp, q.desc.map.buf_id as int, p));
        &&& m.get(b) == Some(bytes[0])
        &&& m.get(b + 1) == Some(bytes[1])
    } by {
        let b = global(q, i)->Some_0;
        lemma_hit(q, false, i, b);
        lemma_hit(q, false, i, b + 1);
    }
}

proof fn lemma_input(g: Projection, a: Fetch, q: Request)
    requires
        input_valid(&g.op, &g.inp),
        a.request(g) == Some(q) && q.dtype == Storage::Bf16,
    ensures
        request(&g.op, &g.inp, &g.launch, g.binding, g.placement, g.lines, a.ctx(), a.thread())
            == Some(q),
        q.supported() && q.barrier == Some(g.initial.address),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        permitted(&g.op, q) == readable_buffer(&g.op, q.desc.map.buf_id as int),
        permitted(&g.op, q) ==> finite(q, &g.inp),
{
    hide(request);
    hide(Request::supported);
    hide(placement::admissible);
    hide(descriptor);
    hide(contains);
    hide(owns);
    hide(operands);
    hide(resolve_target);
    hide(spec_state_well_formed);
    hide(constraints_hold);
    hide(domain_well_formed);
    hide(math_well_formed);
    hide(numerics_well_formed);
    hide(buffer_shape);
    hide(position);
    hide(Storage::finite);
    lemma_request(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        a.ctx(),
        a.thread(),
        q,
    );
    let id = q.desc.map.buf_id;
    if readable_buffer(&g.op, id as int) {
        assert(buffer_input_ok(&g.op, &g.inp, id as int));
        assert forall|i: int|
            0 <= i < q.count() && inside(
                q.shape,
                #[trigger] position(q, i),
            ) implies Storage::Bf16.finite(old_bits(&g.inp, id as int, position(q, i))) by {
            let p = position(q, i);
            assert(old_bits(&g.inp, id as int, p) == ((g.inp.tensors)(id).at)(p));
        }
    }
}

/// An unreadable binding cannot be serviced. For a readable one, establish
/// both data projections without assuming initialized issue bytes, a valid
/// half image, a matching final pair or a consumer observation. `epoch` is
/// the explicit CTA publication index, not the mbarrier generation.
pub proof fn lemma_release(
    g: Projection,
    a: Fetch,
    q: Request,
    h: Seq<Step>,
    prior: Seq<Event>,
    before: Seq<Images>,
    events: Seq<Event>,
    images: Seq<Images>,
    old: Map<int, Cut>,
    epoch: nat,
)
    requires
        a.request(g) == Some(q) && q.dtype == Storage::Bf16,
        h.len() > 0 && h[0] == a.step() && generation::complete(g, h),
        input_valid(&g.op, &g.inp),
        operation::interval(g, q, h, events, images),
        images[0].global == a.thread().mem,
        images[0].bounded() && images[events.len() as int].bounded(),
        readable_buffer(&g.op, q.desc.map.buf_id as int) ==> {
            &&& preserved(q, prior, before)
            &&& before[0].global == a.publication.cta.init.mem
            &&& before[prior.len() as int] == images[0]
            &&& initialized(q, &g.inp, a.publication.cta.init.mem)
        },
    ensures
        q.supported() && q.barrier == Some(g.initial.address),
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        ({
            let now = images[events.len() as int];
            let out = service(
                &g.op,
                &g.inp,
                &g.launch,
                g.binding,
                g.placement,
                g.lines,
                a.ctx(),
                a.thread(),
                images[0].shared,
                now,
            );
            if readable_buffer(&g.op, q.desc.map.buf_id as int) {
                let post = after(q, now);
                let e = record(q, post, epoch);
                &&& permitted(&g.op, q) && initialized(q, &g.inp, a.thread().mem)
                &&& stable(q, images[0], now) && out == Some((q, post))
                &&& post.bounded() && post.global == now.global
                &&& frame(q, now, post, old, e)
                &&& forall|i: int|
                    0 <= i < q.count() ==> #[trigger] cell(q, &g.inp, images[0], now, post, e, i)
            } else {
                !permitted(&g.op, q) && out is None
            }
        }),
{
    hide(Fetch::request);
    hide(Fetch::thread);
    hide(Fetch::ctx);
    hide(Fetch::step);
    hide(generation::reached);
    hide(history::paid);
    hide(set_int_range);
    hide(service);
    hide(readable_buffer);
    hide(credit::outstanding);
    hide(request);
    hide(Request::supported);
    hide(generation::complete);
    hide(input_valid);
    hide(finite);
    hide(lifetime::frame);
    hide(writes);
    hide(Images::bounded);
    hide(initialized);
    hide(preserved);
    hide(operation::interval);
    hide(permitted);
    hide(stable);
    hide(after);
    hide(touched);
    hide(record);
    hide(frame);
    hide(cell);
    lemma_input(g, a, q);
    let now = images[events.len() as int];
    let out = service(
        &g.op,
        &g.inp,
        &g.launch,
        g.binding,
        g.placement,
        g.lines,
        a.ctx(),
        a.thread(),
        images[0].shared,
        now,
    );
    if !readable_buffer(&g.op, q.desc.map.buf_id as int) {
        assert(out is None) by {
            reveal(service);
        }
        return;
    }
    lemma_preserved(q, &g.inp, prior, before);
    assert(initialized(q, &g.inp, images[0].global));
    assert(touched(q, false).subset_of(images[0].global.dom()));
    let post = after(q, now);
    assert(stable(q, images[0], now) && out == Some((q, post)) && post.bounded() && post.global
        == now.global) by {
        let result = operation::lemma_release(g, a, q, h, events, images);
        assert(result == post);
    }
    lemma_copy(q, &g.inp, images[0], now, old, epoch);
}

} // verus!
