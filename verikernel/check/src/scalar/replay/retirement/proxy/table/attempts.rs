//! Project one stream event in operand order. Only the active set deduplicates:
//! a repeated read still has its own witness and a repeated store conflicts.
use super::*;

verus! {

/// One copy of the same dynamic site per occurrence, including aliases.
pub open spec fn project(past: spec_fn(Key) -> Seq<Site>, keys: Seq<Key>, s: Site) -> spec_fn(
    Key,
) -> Seq<Site> {
    |k: Key| past(k) + Seq::new(keys.to_multiset().count(k), |_: int| s)
}

pub open spec fn covers(
    hs: Seq<History>,
    addr: spec_fn(Key) -> u32,
    keys: Seq<Key>,
    event: &Attempt,
) -> bool {
    &&& event.describes(hs[event.id().warp as int])
    &&& forall|i: int|
        0 <= i < keys.len() ==> {
            let k = #[trigger] keys[i];
            &&& addr(k) % 16 == 0 && attempted(hs, addr(k), event.id())
        }
}

/// Readers select the latest writer both before the batch and at the exact
/// occurrence. The result still names the latest writer after all aliases.
pub open spec fn witnesses(
    hs: Seq<History>,
    past: spec_fn(Key) -> Seq<Site>,
    keys: Seq<Key>,
    s: Site,
    writers: Seq<Site>,
) -> bool {
    forall|i: int|
        0 <= i < keys.len() ==> {
            let k = #[trigger] keys[i];
            let w = writers[i];
            let p = project(past, keys.take(i), s)(k);
            &&& ordered(hs, p, s)
            &&& latest(hs, project(past, keys, s)(k), w)
            &&& if writes(hs, s) {
                w == s && keys.to_multiset().count(k) == 1
            } else {
                source(hs, p, s, w) && source(hs, past(k), s, w)
            }
        }
}

proof fn lemma_project(past: spec_fn(Key) -> Seq<Site>, keys: Seq<Key>, k: Key, s: Site)
    ensures
        project(past, keys.push(k), s) == append(project(past, keys, s), k, s),
{
    broadcast use vstd::multiset::group_multiset_axioms;

    vstd::seq_lib::to_multiset_build(keys, k);
    let next = project(past, keys.push(k), s);
    let expected = append(project(past, keys, s), k, s);
    assert forall|q: Key| #[trigger] next(q) == expected(q) by {
        assert(next(q) =~= expected(q));
    }
    assert(next =~= expected);
}

proof fn lemma_more(
    hs: Seq<History>,
    a: u32,
    past: spec_fn(Key) -> Seq<Site>,
    keys: Seq<Key>,
    s: Site,
    writers: Seq<Site>,
    k: Key,
    w: Site,
)
    requires
        writers.len() == keys.len(),
        witnesses(hs, past, keys, s, writers),
        safe(hs, a, project(past, keys, s)(k)),
        safe(hs, a, project(past, keys, s)(k).push(s)),
        if writes(hs, s) {
            w == s
        } else {
            source(hs, project(past, keys, s)(k), s, w)
        },
    ensures
        witnesses(hs, past, keys.push(k), s, writers.push(w)),
{
    broadcast use vstd::multiset::group_multiset_axioms;

    vstd::seq_lib::to_multiset_build(keys, k);
    lemma_project(past, keys, k, s);
    let p = project(past, keys, s)(k);
    let end = p.len() as int;
    assert(p.push(s)[end] == s);
    assert(p.push(s).take(end) =~= p);
    assert(ordered(hs, p, s));
    lemma_append(hs, a, p, s, w);
    if writes(hs, s) {
        // Even the same site cannot be appended a second time as a store.
        if keys.to_multiset().count(k) > 0 {
            assert(p[past(k).len() as int] == s);
        }
        assert(keys.to_multiset().count(k) == 0);
    } else {
        // The suffix contains only this read, never a new source.
        let i = choose|i: int|
            0 <= i < p.len() && #[trigger] p[i] == w && forall|j: int|
                i < j < p.len() ==> !writes(hs, #[trigger] p[j]);
        if i >= past(k).len() {
            assert(p[i] == s);
        }
        assert(past(k)[i] == w);
        assert forall|j: int| i < j < past(k).len() implies !writes(hs, #[trigger] past(k)[j]) by {
            assert(p[j] == past(k)[j]);
        }
        assert(source(hs, past(k), s, w));
    }
    let next = keys.push(k);
    assert forall|i: int| 0 <= i < next.len() implies {
        let q = #[trigger] next[i];
        let v = writers.push(w)[i];
        let before = project(past, next.take(i), s)(q);
        &&& ordered(hs, before, s)
        &&& latest(hs, project(past, next, s)(q), v)
        &&& if writes(hs, s) {
            v == s && next.to_multiset().count(q) == 1
        } else {
            source(hs, before, s, v) && source(hs, past(q), s, v)
        }
    } by {
        if i < keys.len() {
            assert(next.take(i) =~= keys.take(i));
            assert(next[i] == keys[i]);
            if keys[i] == k {
                assert(!writes(hs, s));
                lemma_append(hs, a, p, s, writers[i]);
            }
        } else {
            assert(next.take(i) =~= keys);
        }
    }
}

impl Table {
    /// Use once per resolved slice (A then B for an issue). Writer identities
    /// are proof-only. On error discard this CTA: earlier rows may have changed.
    pub fn attempt_rows(&mut self, keys: &[Key], event: &Attempt) -> (out: Result<
        Ghost<Seq<Site>>,
        Error,
    >)
        ensures
            out is Ok ==> out->Ok_0@.len() == keys.len(),
            out is Ok ==> forall|k: Key|
                !keys@.contains(k) ==> #[trigger] final(self).row(k) == old(self).row(k),
            out is Ok ==> forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && covers(hs, addr, keys@, event) ==> {
                    let next = project(past, keys@, event.id());
                    &&& final(self).represents(hs, addr, next, active.union(keys@.to_set()))
                    &&& witnesses(hs, past, keys@, event.id(), out->Ok_0@)
                    &&& forall|k: Key| addr(k) % 16 == 0 ==> safe(hs, addr(k), #[trigger] next(k))
                },
    {
        let ghost mut writers = Seq::<Site>::empty();
        let mut i = 0;
        let ghost s = event.id();
        proof {
            let empty = keys@.take(0);
            assert(empty.to_set() =~= Set::<Key>::empty());
            assert forall|active: Set<Key>| #[trigger] active.union(empty.to_set()) == active by {
                assert(active.union(empty.to_set()) =~= active);
            }
            assert forall|past: spec_fn(Key) -> Seq<Site>| #[trigger]
                project(past, empty, s) == past by {
                assert forall|k: Key| #[trigger] project(past, empty, s)(k) == past(k) by {
                    vstd::seq_lib::to_multiset_contains(empty, k);
                    assert(project(past, empty, s)(k) =~= past(k));
                }
                assert(project(past, empty, s) =~= past);
            }
        }
        while i < keys.len()
            invariant
                i <= keys.len(),
                writers.len() == i,
                s == event.id(),
                forall|k: Key|
                    !keys@.take(i as int).contains(k) ==> #[trigger] self.row(k) == old(self).row(
                        k,
                    ),
                forall|
                    hs: Seq<History>,
                    addr: spec_fn(Key) -> u32,
                    past: spec_fn(Key) -> Seq<Site>,
                    active: Set<Key>,
                | #[trigger]
                    old(self).represents(hs, addr, past, active) && covers(hs, addr, keys@, event)
                        ==> {
                        let done = keys@.take(i as int);
                        &&& self.represents(
                            hs,
                            addr,
                            project(past, done, s),
                            active.union(done.to_set()),
                        )
                        &&& witnesses(hs, past, done, s, writers)
                    },
            decreases keys.len() - i,
        {
            let k = keys[i];
            let ghost before = *self;
            let result = self.attempt(k, event);
            result?;
            proof {
                let w = result->Ok_0;
                let prefix = writers;
                writers = prefix.push(w);
                let done = keys@.take(i as int);
                assert(keys@.take(i + 1) =~= done.push(k));
                done.lemma_push_to_set_commute(k);
                assert forall|q: Key| !done.push(k).contains(q) implies #[trigger] self.row(q)
                    == old(self).row(q) by {
                    assert(done.push(k)[done.len() as int] == k);
                    assert(q != k);
                    assert(!done.contains(q));
                    assert(self.row(q) == before.row(q));
                    assert(before.row(q) == old(self).row(q));
                }
                assert forall|
                    hs: Seq<History>,
                    addr: spec_fn(Key) -> u32,
                    past: spec_fn(Key) -> Seq<Site>,
                    active: Set<Key>,
                | #[trigger]
                    old(self).represents(hs, addr, past, active) && covers(
                        hs,
                        addr,
                        keys@,
                        event,
                    ) implies {
                    &&& self.represents(
                        hs,
                        addr,
                        project(past, done.push(k), s),
                        active.union(done.push(k).to_set()),
                    )
                    &&& witnesses(hs, past, done.push(k), s, writers)
                } by {
                    let p = project(past, done, s);
                    let touched = active.union(done.to_set());
                    assert(before.represents(hs, addr, p, touched));
                    assert(k == keys@[i as int]);
                    assert(addr(k) % 16 == 0 && attempted(hs, addr(k), s));
                    assert(self.represents(hs, addr, append(p, k, s), touched.insert(k)));
                    before.lemma_key(hs, addr, p, touched, k);
                    lemma_project(past, done, k, s);
                    assert(active.union(done.push(k).to_set()) =~= touched.insert(k));
                    lemma_more(hs, addr(k), past, done, s, prefix, k, w);
                }
            }
            i += 1;
        }
        proof {
            assert(keys@.take(i as int) =~= keys@);
            assert forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && covers(
                    hs,
                    addr,
                    keys@,
                    event,
                ) implies {
                let next = project(past, keys@, s);
                &&& self.represents(hs, addr, next, active.union(keys@.to_set()))
                &&& witnesses(hs, past, keys@, s, writers)
                &&& forall|k: Key| addr(k) % 16 == 0 ==> safe(hs, addr(k), #[trigger] next(k))
            } by {
                let next = project(past, keys@, s);
                assert forall|k: Key| addr(k) % 16 == 0 implies safe(
                    hs,
                    addr(k),
                    #[trigger] next(k),
                ) by {
                    self.lemma_key(hs, addr, next, active.union(keys@.to_set()), k);
                }
            }
        }
        Ok(Ghost(writers))
    }
}

} // verus!
