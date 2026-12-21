//! Public entry point for a sequence of collective exchanges.
use super::certificate::*;
use super::epoch::*;
use super::image::*;
use super::layout::*;
use super::rank::*;
use vstd::prelude::*;

verus! {

/// A schedule for one lane and one fixed address space. Start with cleared
/// flags. Execute accepted groups in order, completing each across all
/// ranks before reusing its buffers. Checking does not launch device work.
pub struct MailboxRing {
    layout: Layout,
    cursor: Cursor,
}

impl MailboxRing {
    pub closed spec fn deployment(&self) -> Layout {
        self.layout
    }

    pub closed spec fn slot(&self) -> u32 {
        self.cursor.slot
    }

    pub open spec fn accepts(&self, a: Scene) -> bool {
        instance(a, &self.deployment(), a.plan, self.prior(), self.other()) && self.slot()
            == a.plan.epoch.slot
    }

    pub closed spec fn prior(&self) -> u32 {
        self.cursor.prior
    }

    pub closed spec fn other(&self) -> u32 {
        self.cursor.other
    }

    pub closed spec fn at(&self, n: nat) -> bool {
        self.cursor.at(n)
    }

    /// Bind the address space. Its geometry is checked at certification.
    pub fn new(layout: Layout) -> (ring: Self)
        ensures
            ring.deployment() == layout,
            ring.at(0),
    {
        Self { layout, cursor: Cursor::new() }
    }

    pub fn layout(&self) -> (l: &Layout)
        ensures
            *l == self.deployment(),
    {
        &self.layout
    }

    /// The slot and generation that must occur in every rank program.
    pub fn next_epoch(&self) -> (ep: Epoch)
        ensures
            ep.slot == self.slot(),
            ep.word != self.prior(),
            forall|n: nat| #[trigger] self.at(n) ==> ep.slot == n % 2 && ep.word == generation(n),
    {
        self.cursor.next()
    }
}

/// The group owns the checked, immutable artifacts in rank order.
pub struct CheckedExchange {
    plan: Plan,
    ranks: Vec<CertifiedRank>,
}

impl CheckedExchange {
    pub closed spec fn operation(&self) -> Plan {
        self.plan
    }

    pub closed spec fn artifacts(&self) -> Seq<CertifiedRank> {
        self.ranks@
    }

    pub fn plan(&self) -> (p: Plan)
        ensures
            p == self.operation(),
    {
        self.plan
    }

    pub fn ranks(&self) -> (rs: &[CertifiedRank])
        ensures
            rs@ == self.artifacts(),
    {
        self.ranks.as_slice()
    }
}

pub open spec fn advances(before: &MailboxRing, after: &MailboxRing, p: Plan) -> bool {
    &&& before.deployment() == after.deployment()
    &&& before.slot() == p.epoch.slot && after.slot() != before.slot()
    &&& after.prior() == before.other()
    &&& forall|a: Scene, b: Scene| #[trigger]
        before.accepts(a) && a.plan == p && #[trigger] after.accepts(b) ==> a.successor(b)
    &&& after.other() == p.epoch.word && p.epoch.word != before.prior()
    &&& forall|n: nat| #[trigger]
        before.at(n) ==> {
            &&& after.at(n + 1)
            &&& p.epoch.slot == n % 2 && p.epoch.word == generation(n)
            &&& n >= 2 ==> p.epoch.slot == (n - 2) % 2 && before.prior() == generation(
                (n - 2) as nat,
            )
        }
}

/// Check the entire group before advancing the schedule. For every valid
/// tile and delivery profile there is a complete execution of the exact
/// programs and all such executions meet the group contract. Each sender
/// must become visible by its fourth acquire. The checker makes no
/// device progress guarantee.
pub fn check_collective_exchange(
    ring: &mut MailboxRing,
    family: Family,
    frames: &[RankFrames],
) -> (res: Result<CheckedExchange, Error>)
    ensures
        res is Err ==> *final(ring) == *old(ring),
        res is Ok ==> {
            let out = res->Ok_0;
            let p = out.operation();
            &&& old(ring).deployment().valid() && p.valid()
            &&& p.family == family && p.world_size == old(ring).deployment().world_size
            &&& bound(out.artifacts(), frames@)
            &&& certified(
                &old(ring).deployment(),
                p,
                old(ring).prior(),
                old(ring).other(),
                out.artifacts(),
            )
            &&& advances(old(ring), final(ring), p)
        },
{
    if !ring.layout.check() || ring.cursor.slot >= 2 {
        return Err(Error::Layout);
    }
    let epoch = ring.cursor.next();
    let plan = Plan { world_size: ring.layout.world_size, family, epoch };
    let ranks = group(frames, plan, ring.layout.target)?;
    proof {
        certify(&ring.layout, plan, ring.cursor.prior, ring.cursor.other, ranks@);
    }
    let next = ring.cursor.advance(epoch);
    proof {
        assert forall|n: nat| #[trigger] ring.at(n) implies {
            &&& next.at(n + 1)
            &&& epoch.slot == n % 2 && epoch.word == generation(n)
            &&& n >= 2 ==> epoch.slot == (n - 2) % 2 && ring.cursor.prior == generation(
                (n - 2) as nat,
            )
        } by {
            lemma_reuse(n);
            assert(ring.cursor.at(n));
        }
    }
    ring.cursor = next;
    Ok(CheckedExchange { plan, ranks })
}

} // verus!
