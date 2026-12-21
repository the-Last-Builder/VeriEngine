//! All ranks issue every release before they poll any sender. Successful
//! delivery on the last probe leaves the guard true at the phase boundary.
use super::aggregate::*;
use super::journal::*;
use super::mailbox::*;
use super::program::*;
use super::trace::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

proof fn publish_all(t: Thread, z: Prefix, count: nat) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        count < t.a.n(),
        z.st.pc == t.a.plan.releases(),
        z.log.len() == t.a.plan.outgoing(),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 4 * count,
        z.log.is_prefix_of(out.log),
        out.log.len() == z.log.len() + 2 * count,
        sent(t.a.plan, t.rank, out.log, count as int),
    decreases count,
{
    if count == 0 {
        return z;
    }
    let p = t.a.plan;
    let r = t.rank;
    let i = count - 1;
    let u = publish_all(t, z, i as nat);
    let q = partner(r, i);
    lemma_partner(p, r, i);
    let out = send(t, u, q);
    chain(z.log, u.log, out.log);
    assert forall|j: int| 0 <= j < count implies {
        let k = #[trigger] partner(r, j);
        recorded(out.log, p.release(r, k), Transfer::Publish(k))
    } by {
        if j < i {
            let k = partner(r, j);
            keep(u.log, out.log, p.release(r, k), Transfer::Publish(k));
        }
    }
    out
}

proof fn poll_all(t: Thread, z: Prefix, count: nat) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        count < t.a.n(),
        z.st.pc == t.a.plan.acquires(),
        z.log.len() == t.a.plan.incoming(),
    ensures
        out.ready(t),
        out.st.pc == z.st.pc + 15 * count,
        z.log.is_prefix_of(out.log),
        out.log.len() == z.log.len() + 5 * count,
        probed(t.a.plan, t.rank, out.log, count as int),
    decreases count,
{
    if count == 0 {
        return z;
    }
    let p = t.a.plan;
    let r = t.rank;
    let i = count - 1;
    let u = poll_all(t, z, i as nat);
    let c = partner(r, i);
    lemma_partner(p, r, i);
    let out = receive(t, u, c);
    chain(z.log, u.log, out.log);
    assert forall|j: int, k: int| 0 <= j < count && 0 <= k < 4 implies #[trigger] recorded(
        out.log,
        p.probe(r, partner(r, j), k),
        Transfer::Probe(partner(r, j), k),
    ) by {
        let sender = partner(r, j);
        if j < i {
            keep(u.log, out.log, p.probe(r, sender, k), Transfer::Probe(sender, k));
        }
    }
    out
}

pub proof fn retain_sent(p: super::layout::Plan, r: int, a: Log, b: Log)
    requires
        a.is_prefix_of(b),
        sent(p, r, a, p.world_size - 1),
    ensures
        sent(p, r, b, p.world_size - 1),
{
    assert forall|i: int| 0 <= i < p.world_size - 1 implies {
        let k = #[trigger] partner(r, i);
        recorded(b, p.release(r, k), Transfer::Publish(k))
    } by {
        let k = partner(r, i);
        keep(a, b, p.release(r, k), Transfer::Publish(k));
    }
}

pub proof fn retain_probes(p: super::layout::Plan, r: int, a: Log, b: Log)
    requires
        a.is_prefix_of(b),
        probed(p, r, a, p.world_size - 1),
    ensures
        probed(p, r, b, p.world_size - 1),
{
    assert forall|i: int, k: int|
        0 <= i < p.world_size - 1 && 0 <= k < 4 implies #[trigger] recorded(
        b,
        p.probe(r, partner(r, i), k),
        Transfer::Probe(partner(r, i), k),
    ) by {
        let c = partner(r, i);
        keep(a, b, p.probe(r, c, k), Transfer::Probe(c, k));
    }
}

proof fn enter(t: Thread, z: Prefix) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        z.st.pc + 2 == t.a.plan.payload(),
    ensures
        out.ready(t),
        out.log == z.log,
        out.st.pc == t.a.plan.payload(),
{
    let u = silent(t, z, spec_set_p(z.st, 0, true));
    assert(u.ready(t));
    let end = (t.ln.len() - 2) as nat;
    crate::model_proofs::operational_state::lemma_find_label_from_complete(t.ln, 1, 0, end);
    assert(spec_find_label(t.ln, 1) is Some);
    silent(t, u, u.st)
}

pub proof fn exchange(t: Thread, z: Prefix) -> (out: Prefix)
    requires
        t.valid(),
        z.ready(t),
        z.st.pc == t.a.plan.releases(),
        z.log.len() == t.a.plan.outgoing(),
    ensures
        out.ready(t),
        out.st.pc == t.a.plan.payload(),
        z.log.is_prefix_of(out.log),
        out.log.len() == t.a.plan.tail(),
        sent(t.a.plan, t.rank, out.log, t.a.n() - 1),
        probed(t.a.plan, t.rank, out.log, t.a.n() - 1),
{
    let n = (t.a.n() - 1) as nat;
    let u = publish_all(t, z, n);
    let v = poll_all(t, u, n);
    chain(z.log, u.log, v.log);
    retain_sent(t.a.plan, t.rank, u.log, v.log);
    enter(t, v)
}

} // verus!
