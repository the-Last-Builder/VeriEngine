//! One table per CTA. Project an attempt onto every resolved key, and close
//! every actual release, even an idle one. Discard the replay on any error:
//! a failed batch or drain may already have updated some rows.
use super::*;
use crate::scalar::replay::fragments::shared::Key;
use std::collections::BTreeMap;

pub mod attempts;

verus! {

pub struct Table {
    rows: BTreeMap<Key, Row>,
    // Only the first touch of a closed row appends its key.
    open: Vec<Key>,
    generation: usize,
}

pub open spec fn empty_past() -> spec_fn(Key) -> Seq<Site> {
    |k: Key| Seq::empty()
}

pub open spec fn append(past: spec_fn(Key) -> Seq<Site>, key: Key, s: Site) -> spec_fn(Key) -> Seq<
    Site,
> {
    |k: Key|
        if k == key {
            past(k).push(s)
        } else {
            past(k)
        }
}

impl Table {
    pub closed spec fn row(&self, k: Key) -> Option<Row> {
        self.rows@.get(k)
    }

    spec fn record(&self, hs: Seq<History>, k: Key, a: u32, p: Seq<Site>, active: bool) -> bool {
        if self.rows@.contains_key(k) {
            &&& p.len() > 0
            &&& self.rows@[k].is_open() == active
            &&& self.rows@[k].represents(hs, a, p)
        } else {
            p == Seq::<Site>::empty() && !active
        }
    }

    /// Address is fixed across the replay, but need only be aligned at
    /// keys actually used. The caller establishes placement and separation.
    pub closed spec fn represents(
        &self,
        hs: Seq<History>,
        addr: spec_fn(Key) -> u32,
        past: spec_fn(Key) -> Seq<Site>,
        active: Set<Key>,
    ) -> bool {
        &&& self.open@.no_duplicates()
        &&& self.open@.to_set() == active
        &&& forall|k: Key| #[trigger] self.record(hs, k, addr(k), past(k), active.contains(k))
    }

    pub proof fn lemma_key(
        &self,
        hs: Seq<History>,
        addr: spec_fn(Key) -> u32,
        past: spec_fn(Key) -> Seq<Site>,
        active: Set<Key>,
        k: Key,
    )
        requires
            self.represents(hs, addr, past, active),
        ensures
            self.row(k) is Some <==> past(k).len() > 0,
            active.contains(k) <==> self.row(k) is Some && self.row(k)->Some_0.is_open(),
            addr(k) % 16 == 0 ==> safe(hs, addr(k), past(k)),
            !active.contains(k) ==> forall|j: int|
                0 <= j < past(k).len() && issue(op(hs, #[trigger] past(k)[j])) ==> finished(
                    hs,
                    past(k)[j],
                ),
    {
        assert(self.record(hs, k, addr(k), past(k), active.contains(k)));
    }

    pub fn empty() -> (t: Self)
        ensures
            forall|hs: Seq<History>, addr: spec_fn(Key) -> u32| #[trigger]
                t.represents(hs, addr, empty_past(), Set::empty()),
    {
        let t = Self { rows: BTreeMap::new(), open: Vec::new(), generation: 0 };
        assert(t.open@.to_set() =~= Set::<Key>::empty());
        t
    }

    pub fn attempt(&mut self, key: Key, event: &Attempt) -> (out: Result<Site, Error>)
        ensures
            out is Ok ==> forall|k: Key|
                k != key ==> #[trigger] final(self).row(k) == old(self).row(k),
            out is Ok ==> forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && addr(key) % 16 == 0 && attempted(
                    hs,
                    addr(key),
                    event.id(),
                ) && event.describes(hs[event.id().warp as int]) ==> {
                    let s = event.id();
                    &&& final(self).represents(hs, addr, append(past, key, s), active.insert(key))
                    &&& safe(hs, addr(key), past(key).push(s))
                    &&& if writes(hs, s) {
                        out->Ok_0 == s
                    } else {
                        source(hs, past(key), s, out->Ok_0)
                    }
                },
    {
        if event.site.generation != self.generation {
            return Err(Error::Position);
        }
        let ghost before;
        let (first, writer) = if let Some(row) = self.rows.get_mut(&key) {
            let first = !row.open;
            proof {
                before = *row;
            }
            let writer = row.attempt(event)?;
            (first, writer)
        } else {
            let mut row = Row::empty();
            proof {
                before = row;
            }
            let writer = row.attempt(event)?;
            self.rows.insert(key, row);
            (true, writer)
        };
        if first {
            self.open.push(key);
        }
        proof {
            let s = event.id();
            assert forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && addr(key) % 16 == 0 && attempted(
                    hs,
                    addr(key),
                    s,
                ) && event.describes(hs[s.warp as int]) implies {
                &&& self.represents(hs, addr, append(past, key, s), active.insert(key))
                &&& safe(hs, addr(key), past(key).push(s))
                &&& if writes(hs, s) {
                    writer == s
                } else {
                    source(hs, past(key), s, writer)
                }
            } by {
                assert(old(self).record(hs, key, addr(key), past(key), active.contains(key)));
                assert(before.represents(hs, addr(key), past(key)));
                assert(self.rows@[key].represents(hs, addr(key), past(key).push(s)));
                assert(first == !active.contains(key));
                if first {
                    old(self).open@.lemma_push_to_set_commute(key);
                }
                assert(self.open@.to_set() =~= active.insert(key));
                assert(self.open@.no_duplicates());
                let next = append(past, key, s);
                assert forall|k: Key| #[trigger]
                    self.record(hs, k, addr(k), next(k), active.insert(key).contains(k)) by {
                    assert(old(self).record(hs, k, addr(k), past(k), active.contains(k)));
                }
            }
        }
        Ok(writer)
    }

    fn close_last(&mut self, cut: &Release) -> (out: Result<(), Error>)
        requires
            old(self).open@.len() > 0,
        ensures
            final(self).open@.len() + 1 == old(self).open@.len(),
            final(self).generation == old(self).generation,
            out is Ok ==> forall|k: Key|
                !old(self).open@.contains(k) ==> {
                    &&& !final(self).open@.contains(k)
                    &&& #[trigger] final(self).row(k) == old(self).row(k)
                },
            out is Ok ==> forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && cut.represents(hs)
                    ==> final(self).represents(hs, addr, past, final(self).open@.to_set()),
    {
        let last = self.open.len() - 1;
        let key = self.open.remove(last);
        let Some(row) = self.rows.get_mut(&key) else { return Err(Error::Position) };
        row.close(cut)?;
        proof {
            assert(old(self).open@ == self.open@.push(key));
            assert(old(self).open@.contains(key));
            assert forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && cut.represents(
                    hs,
                ) implies self.represents(hs, addr, past, self.open@.to_set()) by {
                assert(!self.open@.contains(key)) by {
                    if self.open@.contains(key) {
                        let i = choose|i: int|
                            0 <= i < self.open@.len() && #[trigger] self.open@[i] == key;
                        assert(old(self).open@[i] == old(self).open@.last());
                    }
                }
                assert(active =~= self.open@.to_set().insert(key));
                assert forall|k: Key| #[trigger]
                    self.record(hs, k, addr(k), past(k), self.open@.to_set().contains(k)) by {
                    assert(old(self).record(hs, k, addr(k), past(k), active.contains(k)));
                }
            }
        }
        Ok(())
    }

    pub fn close(&mut self, cut: &Release) -> (out: Result<(), Error>)
        ensures
            out is Ok ==> forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && cut.represents(hs) ==> {
                    &&& final(self).represents(hs, addr, past, Set::empty())
                    &&& forall|k: Key|
                        !active.contains(k) ==> #[trigger] final(self).row(k) == old(self).row(k)
                    &&& forall|k: Key, j: int|
                        0 <= j < past(k).len() && issue(op(hs, #[trigger] past(k)[j])) ==> finished(
                            hs,
                            past(k)[j],
                        )
                },
    {
        if cut.generation != self.generation || self.generation == usize::MAX {
            return Err(Error::Position);
        }
        while !self.open.is_empty()
            invariant
                self.generation == old(self).generation < usize::MAX,
                forall|k: Key|
                    !old(self).open@.contains(k) ==> {
                        &&& !self.open@.contains(k)
                        &&& #[trigger] self.row(k) == old(self).row(k)
                    },
                forall|
                    hs: Seq<History>,
                    addr: spec_fn(Key) -> u32,
                    past: spec_fn(Key) -> Seq<Site>,
                    active: Set<Key>,
                | #[trigger]
                    old(self).represents(hs, addr, past, active) && cut.represents(hs)
                        ==> self.represents(hs, addr, past, self.open@.to_set()),
            decreases self.open.len(),
        {
            self.close_last(cut)?;
        }
        let ghost drained = *self;
        self.generation += 1;
        proof {
            assert(self.open@.to_set() =~= Set::<Key>::empty());
            assert forall|
                hs: Seq<History>,
                addr: spec_fn(Key) -> u32,
                past: spec_fn(Key) -> Seq<Site>,
                active: Set<Key>,
            | #[trigger]
                old(self).represents(hs, addr, past, active) && cut.represents(hs) implies {
                &&& self.represents(hs, addr, past, Set::empty())
                &&& forall|k: Key|
                    !active.contains(k) ==> #[trigger] self.row(k) == old(self).row(k)
                &&& forall|k: Key, j: int|
                    0 <= j < past(k).len() && issue(op(hs, #[trigger] past(k)[j])) ==> finished(
                        hs,
                        past(k)[j],
                    )
            } by {
                let none = Set::<Key>::empty();
                assert(drained.represents(hs, addr, past, none));
                assert forall|k: Key| !active.contains(k) implies #[trigger] self.row(k) == old(
                    self,
                ).row(k) by {
                    assert(drained.row(k) == old(self).row(k));
                }
                assert forall|k: Key| #[trigger]
                    self.record(hs, k, addr(k), past(k), none.contains(k)) by {
                    assert(drained.record(hs, k, addr(k), past(k), none.contains(k)));
                }
                assert forall|k: Key, j: int|
                    0 <= j < past(k).len() && issue(op(hs, #[trigger] past(k)[j])) implies finished(
                    hs,
                    past(k)[j],
                ) by {
                    self.lemma_key(hs, addr, past, Set::empty(), k);
                }
            }
        }
        Ok(())
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst::*, Reg32, Reg64, RegF32};

    const A: Key = (0, 16);
    const B: Key = (1, 16);

    fn step(s: &mut Stream, op: KernelInst) -> Option<Attempt> {
        s.advance(s.count, 3, &op).unwrap()
    }

    fn cut(streams: &mut [Stream], generation: usize) -> Release<'_> {
        for s in &mut *streams {
            step(s, BarSync);
        }
        Release::check(streams, generation, 3).unwrap()
    }

    fn store(s: &mut Stream) -> Attempt {
        step(
            s,
            StMatrixX4B16 {
                addr_r: Reg32 { id: 4 },
                vals_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
                trans: false,
            },
        )
        .unwrap()
    }

    fn read(s: &mut Stream) -> Attempt {
        step(s, WgmmaFence);
        step(
            s,
            WgmmaMmaAsyncSsBf16 {
                d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
                desc_a: Reg64 { id: 0 },
                desc_b: Reg64 { id: 1 },
                n_dim: 8,
                scale_d: false,
                trans_a: false,
                trans_b: false,
            },
        )
        .unwrap()
    }

    fn filled() -> (Table, [Stream; 8], Site, Site) {
        let mut t = Table::empty();
        let mut s = std::array::from_fn(Stream::empty);
        let a = store(&mut s[4]);
        let b = store(&mut s[5]);
        assert_eq!(t.attempt(A, &a), Ok(a.site()));
        assert_eq!(t.attempt(B, &b), Ok(b.site()));
        step(&mut s[4], FenceProxyAsyncSharedCta);
        step(&mut s[5], FenceProxyAsyncSharedCta);
        t.close(&cut(&mut s, 0)).unwrap();
        (t, s, a.site(), b.site())
    }

    #[test]
    fn ss_aliases_and_rs_register_a_follow_each_operand_in_order() {
        let (mut t, mut streams, a, b) = filled();
        for s in &mut streams[..4] {
            let ss = read(s);
            t.attempt_rows(&[A, B, A], &ss).unwrap();
            t.attempt_rows(&[B, A, B], &ss).unwrap();
            assert_eq!(t.open, [A, B]);
            assert_eq!(t.attempt(A, &ss), Ok(a));
            assert_eq!(t.attempt(B, &ss), Ok(b));
            step(s, WgmmaCommitGroup);
            step(s, WgmmaWaitGroup { max_pending: 0 });
            step(s, WgmmaFence);
            let rs = step(
                s,
                WgmmaMmaAsyncRsBf16 {
                    d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
                    a_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
                    desc_b: Reg64 { id: 1 },
                    n_dim: 8,
                    scale_d: false,
                    trans_b: false,
                },
            )
            .unwrap();
            t.attempt_rows(&[], &rs).unwrap();
            t.attempt_rows(&[B, A], &rs).unwrap();
            assert_eq!(t.attempt(B, &rs), Ok(b));
            assert_eq!(t.attempt(A, &rs), Ok(a));
            step(s, WgmmaCommitGroup);
            step(s, WgmmaWaitGroup { max_pending: 0 });
        }
        t.close(&cut(&mut streams, 1)).unwrap();
    }

    #[test]
    fn batches_reject_repeated_stores_stale_sites_and_missing_middle_rows() {
        let (mut t, mut streams, _, _) = filled();
        let write = store(&mut streams[4]);
        assert_eq!(
            t.attempt_rows(&[A, B, A], &write).err(),
            Some(Error::Conflict)
        );
        assert_eq!(t.open, [A, B]);

        let (mut t, mut streams, _, _) = filled();
        let old = store(&mut streams[4]);
        t.attempt_rows(&[A], &old).unwrap();
        t.close(&cut(&mut streams, 1)).unwrap();
        assert_eq!(
            t.attempt_rows(&[(2, 16), A], &old).err(),
            Some(Error::Position)
        );
        assert!(t.open.is_empty());

        let (mut t, mut streams, _, _) = filled();
        let r = read(&mut streams[0]);
        assert_eq!(
            t.attempt_rows(&[A, (2, 16), B], &r).err(),
            Some(Error::MissingWriter)
        );
        assert_eq!(t.open, [A]);
    }

    #[test]
    fn two_slot_batches_follow_republished_writers_through_drain() {
        let slots: [[Key; 128]; 2] =
            std::array::from_fn(|slot| std::array::from_fn(|lane| (slot as u32, 16 * lane as u32)));
        let mut streams: [Stream; 8] = std::array::from_fn(Stream::empty);
        let mut t = Table::empty();
        let mut previous: Option<[Site; 4]> = None;
        for k in 0..=10 {
            let mut next = None;
            if k < 10 {
                let producer = &mut streams[4 + k / 2 % 2];
                let chunks = slots[k % 2].as_chunks::<32>().0;
                next = Some(std::array::from_fn(|i| {
                    let w = store(producer);
                    assert_eq!(w.site().generation, k);
                    t.attempt_rows(&chunks[i], &w).unwrap();
                    w.site()
                }));
                step(producer, FenceProxyAsyncSharedCta);
            }
            if let Some(writers) = previous {
                let rows = &slots[(k - 1) % 2];
                for reader in &mut streams[..4] {
                    let r = read(reader);
                    t.attempt_rows(rows, &r).unwrap();
                    // The N=8 B slice aliases A across two distinct x4 stores.
                    t.attempt_rows(&rows[24..40], &r).unwrap();
                    for (i, &key) in rows.iter().enumerate() {
                        assert_eq!(t.attempt(key, &r), Ok(writers[i / 32]));
                    }
                    step(reader, WgmmaCommitGroup);
                    step(reader, WgmmaWaitGroup { max_pending: 0 });
                }
            }
            t.close(&cut(&mut streams, k)).unwrap();
            previous = next;
        }
    }

    #[test]
    fn batches_cannot_reuse_pending_rows_or_recover_older_publication() {
        let (mut t, mut streams, _, _) = filled();
        for reader in &mut streams[..4] {
            t.attempt_rows(&[B, A, B], &read(reader)).unwrap();
            step(reader, WgmmaCommitGroup);
            step(reader, WgmmaWaitGroup { max_pending: 1 });
        }
        assert_eq!(t.close(&cut(&mut streams, 1)), Err(Error::Pending));

        let (mut t, mut streams, _, _) = filled();
        t.attempt_rows(&[A], &store(&mut streams[4])).unwrap();
        t.close(&cut(&mut streams, 1)).unwrap();
        assert_eq!(
            t.attempt_rows(&[B, A], &read(&mut streams[0])).err(),
            Some(Error::MissingProxy)
        );
        assert_eq!(t.open, [B]);
    }

    #[test]
    fn idle_release_preserves_distinct_writers_and_aliases_drain_once() {
        let (mut t, mut s, a, b) = filled();
        t.close(&cut(&mut s, 1)).unwrap();
        for reader in &mut s[..4] {
            let r = read(reader);
            assert_eq!(t.attempt(A, &r), Ok(a));
            assert_eq!(t.attempt(B, &r), Ok(b));
            assert_eq!(t.attempt(A, &r), Ok(a));
            step(reader, WgmmaCommitGroup);
            step(reader, WgmmaWaitGroup { max_pending: 0 });
        }
        t.close(&cut(&mut s, 2)).unwrap();
        let next = store(&mut s[5]);
        assert_eq!(t.attempt(A, &next), Ok(next.site()));
        step(&mut s[5], FenceProxyAsyncSharedCta);
        t.close(&cut(&mut s, 3)).unwrap();
        let r = read(&mut s[0]);
        assert_eq!(t.attempt(A, &r), Ok(next.site()));
        assert_eq!(t.attempt(B, &r), Ok(b));
    }

    #[test]
    fn drain_checks_each_active_key_not_just_the_last_one() {
        let (mut t, mut s, a, b) = filled();
        for reader in &mut s[..4] {
            assert_eq!(t.attempt(A, &read(reader)), Ok(a));
            step(reader, WgmmaCommitGroup);
        }
        for reader in &mut s[4..] {
            assert_eq!(t.attempt(B, &read(reader)), Ok(b));
            step(reader, WgmmaCommitGroup);
            step(reader, WgmmaWaitGroup { max_pending: 0 });
        }
        assert_eq!(t.close(&cut(&mut s, 1)), Err(Error::Pending));
    }

    #[test]
    fn producers_are_exclusive_and_cannot_supply_a_different_region() {
        let mut t = Table::empty();
        let mut s: [Stream; 8] = std::array::from_fn(Stream::empty);
        let w = store(&mut s[4]);
        t.attempt(A, &w).unwrap();
        step(&mut s[4], FenceProxyAsyncSharedCta);
        t.close(&cut(&mut s, 0)).unwrap();
        assert_eq!(t.attempt(B, &read(&mut s[0])), Err(Error::MissingWriter));

        let (mut t, mut s, _, _) = filled();
        let w = store(&mut s[4]);
        t.attempt(A, &w).unwrap();
        assert_eq!(t.attempt(A, &w), Err(Error::Conflict));

        let (mut t, mut s, a, _) = filled();
        assert_eq!(t.attempt(A, &read(&mut s[0])), Ok(a));
        assert_eq!(t.attempt(A, &store(&mut s[4])), Err(Error::Conflict));

        let (mut t, mut s, _, _) = filled();
        t.attempt(A, &store(&mut s[4])).unwrap();
        assert_eq!(t.attempt(A, &read(&mut s[0])), Err(Error::Conflict));
    }

    #[test]
    fn fresh_keys_and_empty_cuts_cannot_skip_or_replay_a_generation() {
        let mut s = [Stream::empty(0)];
        let old = store(&mut s[0]);
        let mut t = Table::empty();
        let first = cut(&mut s, 0);
        t.close(&first).unwrap();
        assert_eq!(t.attempt(A, &old), Err(Error::Position));

        let mut t = Table::empty();
        t.close(&first).unwrap();
        assert_eq!(t.close(&first), Err(Error::Position));

        assert_eq!(
            Table::empty().attempt(A, &store(&mut s[0])),
            Err(Error::Position)
        );
        assert_eq!(Table::empty().close(&cut(&mut s, 1)), Err(Error::Position));
    }
}
