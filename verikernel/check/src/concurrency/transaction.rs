//! Account one generation of a placed barrier. A successful check proves
//! counter progress for all orders of those arrivals and byte credits. The
//! enclosing service still owes the actual object, issuer set, copy extents,
//! publication ordering, consumer cursor and eventual service of outstanding work.
use crate::model_proofs::satisfaction_grouped::phase_balance::*;
use verikernel_model::ir::KernelInst;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase::{self, balance::*, *};
use vstd::prelude::*;

verus! {

/// A finite counter summary, not a kernel verdict or a hardware wait result.
#[derive(Debug)]
pub struct Barrier {
    expected: u32,
    generation: u64,
}

struct Total {
    arrivals: u32,
    expect: u32,
    credit: u32,
}

impl Total {
    spec fn remaining(&self) -> Remaining {
        Remaining {
            arrivals: self.arrivals as nat,
            expect: self.expect as nat,
            credit: self.credit as nat,
        }
    }
}

/// Process the suffix first to exhibit a concrete order alongside the totals.
fn total(steps: &[Change]) -> (res: Option<Total>)
    ensures
        res is Some ==> possible(res->Some_0.remaining()) && schedule(
            res->Some_0.remaining(),
            steps@,
        ),
{
    let mut t = Total { arrivals: 0, expect: 0, credit: 0 };
    let mut i = steps.len();
    assert(steps@.skip(i as int).len() == 0);
    while i > 0
        invariant
            i <= steps.len(),
            possible(t.remaining()),
            schedule(t.remaining(), steps@.skip(i as int)),
        decreases i,
    {
        let ghost suffix = t.remaining();
        i -= 1;
        match steps[i] {
            Change::Arrive(bytes) => {
                if t.arrivals == 1048575 || bytes > 1048575 - t.expect {
                    return None;
                }
                t.arrivals += 1;
                t.expect += bytes;
            },
            Change::Complete(bytes) => {
                if bytes == 0 || bytes > 1048575 - t.credit {
                    return None;
                }
                t.credit += bytes;
            },
        }
        proof {
            let s = steps@.skip(i as int);
            assert(s.drop_first() =~= steps@.skip(i + 1));
            assert(consumes(t.remaining(), s[0], suffix));
            assert(schedule(t.remaining(), s));
        }
    }
    assert(steps@.skip(0) =~= steps@);
    Some(t)
}

impl Barrier {
    pub closed spec fn begins(&self, b: Phase) -> bool {
        &&& phase::valid(b) && b.observed && b.pending == b.expected && b.debt == 0
        &&& self.expected == b.expected && self.generation == b.generation
    }

    /// The fence is an instruction to account for, not proof that it has
    /// executed on the required path or that the other participants saw it.
    pub fn published(init: &KernelInst, fence: &KernelInst) -> (out: Option<Self>)
        ensures
            out is Some ==> {
                &&& (*init) is MbarrierInit && (*fence) is FenceProxyAsyncSharedCta
                &&& forall|a: int| #[trigger]
                    out->Some_0.begins(
                        phase::start(a, (*init)->MbarrierInit_expected_arrivals as nat),
                    )
            },
    {
        let KernelInst::MbarrierInit { expected_arrivals, .. } = init else {
            return None;
        };
        if *expected_arrivals == 0 || *expected_arrivals > 1048575
            || !matches!(fence,KernelInst::FenceProxyAsyncSharedCta) {
            return None;
        }
        Some(Self { expected: *expected_arrivals, generation: 0 })
    }

    /// Construct a published barrier from `MbarrierInit` and either CTA async-proxy
    /// or cluster release initialization fence (`FenceProxyAsyncSharedCta` or
    /// `FenceMbarrierInitReleaseCluster`).
    pub fn published_any_fence(init: &KernelInst, fence: &KernelInst) -> (out: Option<Self>)
        ensures
            out is Some ==> {
                &&& (*init) is MbarrierInit
                &&& ((*fence) is FenceProxyAsyncSharedCta || (
                *fence) is FenceMbarrierInitReleaseCluster)
                &&& forall|a: int| #[trigger]
                    out->Some_0.begins(
                        phase::start(a, (*init)->MbarrierInit_expected_arrivals as nat),
                    )
            },
    {
        let KernelInst::MbarrierInit { expected_arrivals, .. } = init else {
            return None;
        };
        if *expected_arrivals == 0 || *expected_arrivals > 1048575
            || !matches!(
            fence,
            KernelInst::FenceProxyAsyncSharedCta | KernelInst::FenceMbarrierInitReleaseCluster
        ) {
            return None;
        }
        Some(Self { expected: *expected_arrivals, generation: 0 })
    }

    /// Current monotonic generation counter tracked independently of the 1-bit parity.
    pub fn generation(&self) -> (g: u64)
        ensures
            forall|b: Phase| #[trigger] self.begins(b) ==> b.generation == g as nat,
    {
        self.generation
    }

    /// Account one phase with exact arrival count `arrivals`, expected transaction bytes
    /// `expect_bytes`, and credited completion bytes `credit_bytes`, establishing an
    /// explicit balanced schedule for all interleavings without per-thread allocation.
    pub fn check_tx_phase(
        &mut self,
        ordinal: u64,
        bit: u32,
        arrivals: u32,
        expect_bytes: u32,
        credit_bytes: u32,
    ) -> (ok: bool)
        ensures
            !ok ==> *final(self) == *old(self),
            ok ==> forall|b: Phase| #[trigger]
                old(self).begins(b) ==> {
                    let r = Remaining {
                        arrivals: arrivals as nat,
                        expect: expect_bytes as nat,
                        credit: credit_bytes as nat,
                    };
                    &&& b.generation == ordinal && bit == ordinal % 2
                    &&& arrivals == b.expected && expect_bytes == credit_bytes
                    &&& balanced(b, r)
                    &&& exists|steps: Seq<Change>| #[trigger] schedule(r, steps)
                    &&& final(self).begins(Phase { generation: b.generation + 1, ..b })
                },
    {
        if ordinal != self.generation || bit != (ordinal % 2) as u32 || ordinal == u64::MAX {
            return false;
        }
        if arrivals != self.expected || expect_bytes != credit_bytes || expect_bytes > 1048575 {
            return false;
        }
        self.generation += 1;
        proof {
            let r = Remaining {
                arrivals: arrivals as nat,
                expect: expect_bytes as nat,
                credit: credit_bytes as nat,
            };
            assert forall|b: Phase| #[trigger] old(self).begins(b) implies {
                &&& b.generation == ordinal && bit == ordinal % 2
                &&& arrivals == b.expected && expect_bytes == credit_bytes
                &&& balanced(b, r)
                &&& exists|steps: Seq<Change>| #[trigger] schedule(r, steps)
                &&& self.begins(Phase { generation: b.generation + 1, ..b })
            } by {
                lemma_tx_phase_schedule(arrivals, expect_bytes);
            }
        }
        true
    }

    /// `ordinal` counts this consumer's prior phases on this object. It must
    /// not be inferred from a parity match or from the producer's cursor.
    pub fn check(&mut self, ordinal: u64, bit: u32, steps: &[Change]) -> (ok: bool)
        ensures
            !ok ==> *final(self) == *old(self),
            ok ==> forall|b: Phase| #[trigger]
                old(self).begins(b) ==> {
                    &&& b.generation == ordinal && bit == ordinal % 2
                    &&& exists|r: Remaining| #[trigger] balanced(b, r) && schedule(r, steps@)
                    &&& final(self).begins(Phase { generation: b.generation + 1, ..b })
                },
    {
        if ordinal != self.generation || bit != (ordinal % 2) as u32 || ordinal == u64::MAX {
            return false;
        }
        let Some(t) = total(steps) else {
            return false;
        };
        if t.arrivals != self.expected || t.expect != t.credit {
            return false;
        }
        self.generation += 1;
        assert forall|b: Phase| #[trigger] old(self).begins(b) implies {
            &&& b.generation == ordinal && bit == ordinal % 2
            &&& exists|r: Remaining| #[trigger] balanced(b, r) && schedule(r, steps@)
            &&& self.begins(Phase { generation: b.generation + 1, ..b })
        } by {
            assert(balanced(b, t.remaining()));
        }
        true
    }
}

/// Lift the checked totals to a different interleaving, including completion
/// in smaller pieces. An unserved suffix is never silently counted as done.
pub proof fn lemma_order(b: Phase, r: Remaining, steps: Seq<Change>, actual: Seq<Change>)
    requires
        balanced(b, r),
        schedule(r, steps),
        schedule(r, actual),
    ensures
        execute(b, steps) == execute(b, actual),
        execute(b, actual) == Some(
            Phase {
                generation: b.generation + 1,
                pending: b.expected,
                debt: 0,
                observed: false,
                ..b
            },
        ),
        forall|i: int|
            0 <= i < actual.len() ==> {
                let pre = #[trigger] execute(b, actual.take(i));
                &&& pre is Some && pre->Some_0.generation == b.generation && phase::valid(
                    pre->Some_0,
                )
            },
{
    lemma_schedule(b, r, steps);
    lemma_schedule(b, r, actual);
}

proof fn lemma_plain_arrivals_schedule(n: u32) -> (steps: Seq<Change>)
    requires
        n <= 1048575,
    ensures
        schedule(Remaining { arrivals: n as nat, expect: 0, credit: 0 }, steps),
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let rest = lemma_plain_arrivals_schedule((n - 1) as u32);
        let steps = seq![Change::Arrive(0)] + rest;
        let r = Remaining { arrivals: n as nat, expect: 0, credit: 0 };
        let t = Remaining { arrivals: (n - 1) as nat, expect: 0, credit: 0 };
        assert(steps[0] == Change::Arrive(0));
        assert(steps.drop_first() =~= rest);
        assert(consumes(r, steps[0], t));
        steps
    }
}

proof fn lemma_tx_phase_schedule(arrivals: u32, tx_bytes: u32) -> (steps: Seq<Change>)
    requires
        0 < arrivals <= 1048575,
        tx_bytes <= 1048575,
    ensures
        schedule(
            Remaining {
                arrivals: arrivals as nat,
                expect: tx_bytes as nat,
                credit: tx_bytes as nat,
            },
            steps,
        ),
{
    let tail = lemma_plain_arrivals_schedule((arrivals - 1) as u32);
    let r = Remaining {
        arrivals: arrivals as nat,
        expect: tx_bytes as nat,
        credit: tx_bytes as nat,
    };
    if tx_bytes == 0 {
        lemma_plain_arrivals_schedule(arrivals)
    } else {
        let t1 = Remaining { arrivals: (arrivals - 1) as nat, expect: 0, credit: tx_bytes as nat };
        let t2 = Remaining { arrivals: (arrivals - 1) as nat, expect: 0, credit: 0 };
        let s1 = seq![Change::Complete(tx_bytes)] + tail;
        assert(s1[0] == Change::Complete(tx_bytes));
        assert(s1.drop_first() =~= tail);
        assert(consumes(t1, s1[0], t2));
        assert(schedule(t1, s1));
        let steps = seq![Change::Arrive(tx_bytes)] + s1;
        assert(steps[0] == Change::Arrive(tx_bytes));
        assert(steps.drop_first() =~= s1);
        assert(consumes(r, steps[0], t1));
        steps
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use phase::Change::{Arrive, Complete};
    use verikernel_model::ir::{KernelInst::*, MbarTarget};

    fn initialize(expected_arrivals: u32) -> KernelInst {
        MbarrierInit {
            target: MbarTarget::StaticRegion { region_id: 1 },
            expected_arrivals,
        }
    }

    #[test]
    fn requires_initialization_publication_and_exact_arrivals_and_credits() {
        let proxy = FenceProxyAsyncSharedCta;
        assert!(Barrier::published(&BarSync, &proxy).is_none());
        assert!(Barrier::published(&initialize(1), &BarSync).is_none());
        assert!(Barrier::published(&initialize(0), &proxy).is_none());
        assert!(Barrier::published(&initialize(1 << 20), &proxy).is_none());
        let mut b = Barrier::published(&initialize(1), &proxy).unwrap();
        let good = [Arrive(16384), Complete(16384)];
        assert!(!b.check(0, 1, &good));
        assert!(!b.check(0, 0, &[]));
        assert!(!b.check(0, 0, &[Complete(16384)]));
        assert!(!b.check(0, 0, &[Arrive(16384), Complete(8192)]));
        assert!(!b.check(0, 0, &[Arrive(16384), Complete(16385)]));
        assert!(!b.check(0, 0, &[Arrive(0), Complete(0)]));
        assert!(!b.check(0, 0, &[Arrive(1 << 20), Complete(1 << 20)]));
        assert!(b.check(0, 0, &good));
    }

    #[test]
    fn two_slots_revisit_the_same_bit_without_accepting_a_stale_consumer() {
        let mut slots =
            [0, 1].map(|_| Barrier::published(&initialize(2), &FenceProxyAsyncSharedCta).unwrap());
        for i in 0..8 {
            let b = &mut slots[i % 2];
            let ordinal = (i / 2) as u64;
            let bit = (ordinal % 2) as u32;
            let split = [Complete(16), Arrive(32), Complete(16), Arrive(0)];
            if ordinal >= 2 {
                assert!(!b.check(ordinal - 2, bit, &split));
            }
            assert!(!b.check(ordinal + 2, bit, &split));
            assert!(!b.check(ordinal, bit, &split[..3]));
            assert!(b.check(ordinal, bit, &split));
        }
    }
}
