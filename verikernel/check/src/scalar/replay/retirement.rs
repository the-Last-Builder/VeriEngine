//! Feed one accepted instruction per dynamic warpgroup event. Keep tickets
//! with their issuing stream; a ticket denotes a batch, not an issue identity.
use verikernel_model::ir::{KernelInst, WGMMA_MAX_PENDING};
use verikernel_model::warp::retirement::*;
use vstd::prelude::*;

verus! {

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Ticket {
    group: u64,
}

impl Ticket {
    pub closed spec fn number(self) -> nat {
        self.group as nat
    }

    pub open spec fn labels(self, h: Seq<KernelInst>, i: int) -> bool {
        issued(h, i) && self.number() == ticket(h, i)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidWait,
    CounterOverflow,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Retirement {
    committed: u64,
    released: u64,
    // Greatest issued ticket, zero if none. Trailing empty groups don't matter at exit.
    latest: u64,
}

impl Retirement {
    pub closed spec fn represents(self, h: Seq<KernelInst>) -> bool {
        &&& self.committed == commits(h)
        &&& self.released <= self.committed
        &&& self.latest <= self.committed + 1
        &&& forall|i: int| 0 <= i < h.len() ==> valid_wait(#[trigger] h[i])
        &&& self.latest == 0 || exists|i: int| #[trigger]
            issued(h, i) && ticket(h, i) == self.latest
        &&& forall|i: int| #[trigger]
            issued(h, i) ==> {
                &&& ticket(h, i) <= self.latest
                &&& (ticket(h, i) <= self.released <==> guaranteed(h, i))
            }
    }

    pub fn empty() -> (state: Self)
        ensures
            state.represents(Seq::empty()),
    {
        Retirement { committed: 0, released: 0, latest: 0 }
    }

    pub fn complete(self, t: Ticket) -> (done: bool)
        ensures
            forall|h: Seq<KernelInst>, i: int|
                self.represents(h) && #[trigger] t.labels(h, i) ==> (done <==> guaranteed(h, i)),
    {
        t.group <= self.released
    }

    pub fn drained(self) -> (done: bool)
        ensures
            forall|h: Seq<KernelInst>| #[trigger]
                self.represents(h) ==> (done <==> forall|i: int| #[trigger]
                    issued(h, i) ==> guaranteed(h, i)),
    {
        self.latest <= self.released
    }

    pub fn has_open(self) -> (open: bool)
        ensures
            forall|h: Seq<KernelInst>| #[trigger]
                self.represents(h) ==> (open <==> exists|i: int| #[trigger] open_issue(h, i)),
    {
        proof {
            assert forall|h: Seq<KernelInst>| #[trigger] self.represents(h) implies (self.latest
                > self.committed <==> exists|i: int| #[trigger] open_issue(h, i)) by {
                if self.latest > self.committed {
                    let i = choose|i: int| issued(h, i) && ticket(h, i) == self.latest;
                    lemma_group(h, i);
                    assert(open_issue(h, i));
                } else if exists|i: int| #[trigger] open_issue(h, i) {
                    let i = choose|i: int| open_issue(h, i);
                    lemma_group(h, i);
                }
            }
        }
        self.latest > self.committed
    }

    proof fn lemma_advance(self, h: Seq<KernelInst>, op: KernelInst, next: Self)
        requires
            self.represents(h),
            valid_wait(op),
            next.committed == self.committed + if op is WgmmaCommitGroup {
                1int
            } else {
                0int
            },
            next.latest == if issue(op) {
                self.committed + 1
            } else {
                self.latest as int
            },
            next.released == match op {
                KernelInst::WgmmaWaitGroup { max_pending } => {
                    if self.committed - max_pending > self.released {
                        self.committed - max_pending
                    } else {
                        self.released as int
                    }
                },
                _ => self.released as int,
            },
        ensures
            next.represents(h.push(op)),
    {
        lemma_push(h, op);
        let p = h.push(op);
        let end = h.len() as int;
        assert forall|i: int| 0 <= i < p.len() implies valid_wait(#[trigger] p[i]) by {
            if i < end {
                assert(p[i] == h[i]);
            }
        }
        if issue(op) {
            assert(issued(p, end) && ticket(p, end) == next.latest);
        } else if self.latest != 0 {
            let i = choose|i: int| issued(h, i) && ticket(h, i) == self.latest;
            lemma_extend(h, i, op);
            assert(issued(p, i) && ticket(p, i) == next.latest);
        }
        assert forall|i: int| #[trigger] issued(p, i) implies {
            &&& ticket(p, i) <= next.latest
            &&& (ticket(p, i) <= next.released <==> guaranteed(p, i))
        } by {
            if i == end {
                assert(issue(op));
                assert(ticket(p, i) == self.committed + 1);
                assert(!guaranteed(p, i));
            } else {
                assert(issued(h, i));
                assert(ticket(h, i) <= self.latest);
                assert(ticket(h, i) <= self.released <==> guaranteed(h, i));
                lemma_extend(h, i, op);
            }
        }
    }

    /// No log is kept. Overflow stops replay instead of reusing an old label.
    pub fn advance(self, op: &KernelInst) -> (out: Result<(Self, Option<Ticket>), Error>)
        ensures
            (out == Err(Error::InvalidWait) <==> !valid_wait(*op)),
            forall|h: Seq<KernelInst>| #[trigger]
                self.represents(h) ==> (out == Err(Error::CounterOverflow) <==> (issue(*op)
                    || *op is WgmmaCommitGroup) && commits(h) == u64::MAX),
            out is Ok ==> {
                let (next, label) = out->Ok_0;
                &&& (label is Some <==> issue(*op))
                &&& forall|h: Seq<KernelInst>| #[trigger]
                    self.represents(h) ==> {
                        &&& next.represents(h.push(*op))
                        &&& label is Some ==> label->Some_0.labels(h.push(*op), h.len() as int)
                    }
            },
    {
        let mut next = self;
        let mut label = None;
        match op {
            KernelInst::WgmmaMmaAsyncSsBf16 { .. } | KernelInst::WgmmaMmaAsyncRsBf16 { .. } => {
                if self.committed == u64::MAX {
                    return Err(Error::CounterOverflow);
                }
                next.latest = self.committed + 1;
                label = Some(Ticket { group: next.latest });
            },
            KernelInst::WgmmaCommitGroup => {
                if self.committed == u64::MAX {
                    return Err(Error::CounterOverflow);
                }
                next.committed = self.committed + 1;
            },
            KernelInst::WgmmaWaitGroup { max_pending } => {
                if *max_pending > WGMMA_MAX_PENDING {
                    return Err(Error::InvalidWait);
                }
                let n = *max_pending as u64;
                if self.committed > n && self.committed - n > self.released {
                    next.released = self.committed - n;
                }
            },
            _ => {},
        }
        proof {
            assert forall|h: Seq<KernelInst>| #[trigger] self.represents(h) implies {
                &&& next.represents(h.push(*op))
                &&& label is Some ==> label->Some_0.labels(h.push(*op), h.len() as int)
            } by {
                self.lemma_advance(h, *op, next);
                lemma_push(h, *op);
            }
        }
        Ok((next, label))
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst::*, Reg32, Reg64, RegF32};

    fn ss() -> KernelInst {
        WgmmaMmaAsyncSsBf16 {
            d_regs: (0..4).map(|id| RegF32 { id }).collect(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        }
    }

    fn rs() -> KernelInst {
        WgmmaMmaAsyncRsBf16 {
            d_regs: (4..8).map(|id| RegF32 { id }).collect(),
            a_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_b: false,
        }
    }

    fn step(state: &mut Retirement, op: &KernelInst) -> Option<Ticket> {
        let (next, label) = state.advance(op).unwrap();
        *state = next;
        label
    }

    fn commit(state: &mut Retirement) {
        assert_eq!(step(state, &WgmmaCommitGroup), None);
    }

    fn wait(state: &mut Retirement, max_pending: u32) {
        assert_eq!(step(state, &WgmmaWaitGroup { max_pending }), None);
    }

    #[test]
    fn wait_does_not_commit_an_open_batch() {
        let mut s = Retirement::empty();
        assert!(s.drained() && !s.has_open());
        wait(&mut s, 0);
        let a = step(&mut s, &ss()).unwrap();
        wait(&mut s, 0);
        assert!(s.has_open() && !s.complete(a) && !s.drained());
        assert_eq!(step(&mut s, &rs()), Some(a));
        commit(&mut s);
        assert!(!s.has_open() && !s.complete(a) && !s.drained());
        for op in [
            WgmmaFence,
            BarSync,
            BulkCommitGroup,
            BulkWaitGroup {
                max_pending: 0,
                read_only: false,
            },
            FenceProxyAsyncSharedCta,
        ] {
            assert_eq!(s.advance(&op), Ok((s, None)));
        }
        wait(&mut s, 0);
        assert!(s.complete(a) && s.drained());
    }

    #[test]
    fn only_a_covering_wait_releases_each_group() {
        let mut s = Retirement::empty();
        let a = step(&mut s, &ss()).unwrap();
        commit(&mut s);
        let b = step(&mut s, &rs()).unwrap();
        commit(&mut s);
        wait(&mut s, 1);
        assert!(s.complete(a) && !s.complete(b) && !s.drained());
        wait(&mut s, 0);
        assert!(s.complete(a) && s.complete(b) && s.drained());
        wait(&mut s, 7);
        assert!(s.complete(a) && s.complete(b) && s.drained());
    }

    #[test]
    fn wait_drains_older_work_while_the_next_batch_is_open() {
        let mut s = Retirement::empty();
        let a = step(&mut s, &ss()).unwrap();
        commit(&mut s);
        let b = step(&mut s, &rs()).unwrap();
        wait(&mut s, 0);
        assert!(s.complete(a) && !s.complete(b) && s.has_open() && !s.drained());
        commit(&mut s);
        assert!(!s.complete(b) && !s.has_open() && !s.drained());
    }

    #[test]
    fn empty_groups_age_the_suffix_without_adding_work() {
        let mut s = Retirement::empty();
        commit(&mut s);
        assert!(s.drained());
        let a = step(&mut s, &ss()).unwrap();
        commit(&mut s);
        for _ in 0..6 {
            commit(&mut s);
        }
        wait(&mut s, 7);
        assert!(!s.complete(a) && !s.drained());
        commit(&mut s);
        assert!(!s.complete(a));
        assert_eq!(
            s.advance(&WgmmaWaitGroup { max_pending: 8 }),
            Err(Error::InvalidWait)
        );
        wait(&mut s, 7);
        assert!(s.complete(a) && s.drained());
    }

    #[test]
    fn loop_visits_do_not_alias_an_older_slot_generation() {
        let mut s = Retirement::empty();
        let issue_pc = ss();
        let mut slots = [None; 2];
        for visit in 0..12 {
            let slot = &mut slots[visit % 2];
            let current = step(&mut s, &issue_pc).unwrap();
            if let Some(old) = slot.replace(current) {
                assert!(s.complete(old) && !s.complete(current));
            }
            commit(&mut s);
            wait(&mut s, 1);
            assert!(!s.complete(current) && !s.drained());
        }
        wait(&mut s, 0);
        assert!(s.drained());
    }

    #[test]
    fn last_representable_group_can_still_drain() {
        let mut s = Retirement {
            committed: u64::MAX - 1,
            released: 0,
            latest: 0,
        };
        let a = step(&mut s, &rs()).unwrap();
        commit(&mut s);
        assert_eq!(s.advance(&ss()), Err(Error::CounterOverflow));
        assert_eq!(s.advance(&WgmmaCommitGroup), Err(Error::CounterOverflow));
        assert!(!s.complete(a));
        wait(&mut s, 0);
        assert!(s.complete(a) && s.drained());
    }
}
