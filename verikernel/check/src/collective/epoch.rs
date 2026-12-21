//! Two slots, with a new generation on every reuse.
use vstd::prelude::*;

verus! {

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Epoch {
    pub slot: u32,
    pub word: u32,
}

/// Record the two most recent writes in the order the slots will be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cursor {
    pub slot: u32,
    pub prior: u32,
    pub other: u32,
}

pub open spec fn generation(n: nat) -> int {
    1int + (n / 2) % 2
}

pub open spec fn previous(n: nat) -> int {
    if n < 2 {
        0
    } else {
        generation((n - 2) as nat)
    }
}

pub proof fn lemma_reuse(n: nat)
    ensures
        previous(n) != generation(n),
        n >= 2 ==> n % 2 == (n - 2) % 2 && previous(n) == generation((n - 2) as nat),
        n > 0 ==> n % 2 != (n - 1) % 2,
{
}

impl Cursor {
    pub(super) open spec fn at(self, n: nat) -> bool {
        &&& self.slot == n % 2
        &&& self.prior == previous(n)
        &&& self.other == previous(n + 1)
    }

    pub(super) fn new() -> (c: Self)
        ensures
            c.at(0),
    {
        Self { slot: 0, prior: 0, other: 0 }
    }

    pub(super) fn next(&self) -> (ep: Epoch)
        ensures
            ep.slot == self.slot,
            ep.word != self.prior,
            1 <= ep.word <= 2,
            forall|n: nat| #[trigger] self.at(n) ==> ep.word == generation(n),
    {
        Epoch {
            slot: self.slot,
            word: if self.prior == 1 {
                2
            } else {
                1
            },
        }
    }

    pub(super) fn advance(&self, ep: Epoch) -> (out: Cursor)
        requires
            self.slot < 2,
            forall|n: nat| #[trigger] self.at(n) ==> ep.word == generation(n),
        ensures
            out.slot < 2 && out.slot != self.slot,
            out.prior == self.other,
            out.other == ep.word,
            forall|n: nat| #[trigger] self.at(n) ==> out.at(n + 1),
    {
        let out = Cursor { slot: 1 - self.slot, prior: self.other, other: ep.word };
        proof {
            assert forall|n: nat| #[trigger] self.at(n) implies out.at(n + 1) by {
                assert(previous(n + 2) == generation(n));
                assert(ep.word == generation(n));
                assert((n + 1) % 2 == 1 - self.slot);
            }
        }
        out
    }
}

} // verus!
