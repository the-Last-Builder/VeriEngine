//! Carry both physical mailbox slots across a completed exchange.
//! Each active word has one synchronized writer. All inactive words
//! survive byte for byte, including both unused diagonal entries.
use super::cell::*;
use super::history::*;
use super::image::*;
use super::journal::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::peer::*;
use vstd::prelude::*;

verus! {

pub open spec fn unchanged(h: SysHistory, addr: int) -> bool {
    forall|w: SysLoc|
        present(h, w) ==> {
            let e = (#[trigger] access(h, w)).event;
            e.is_write ==> e.addr + e.width <= addr || addr + 4 <= e.addr
        }
}

impl Scene {
    pub open spec fn successor(self, b: Scene) -> bool {
        &&& b.valid() && self.layout == b.layout
        &&& self.plan.epoch.slot != b.plan.epoch.slot
        &&& b.prior == self.other && b.other == self.plan.epoch.word
    }

    pub open spec fn carried(self, h: SysHistory, b: Scene, x: Cell) -> bool {
        let addr = x.addr(&self.layout);
        let new = spec_mem_bytes_le(b.init(), addr);
        match x {
            Cell::Flag(q, c, slot) if c != q && slot == self.plan.epoch.slot => {
                let w = self.releases()(c as nat, q as nat);
                let last = self.polls()(q as nat, c as nat)[3];
                &&& unique_epoch_release(h, c, addr, self.plan.epoch.word as int, w)
                &&& synchronizes(h, w, last)
                &&& new == access(h, w).event.bytes
            },
            _ => unchanged(h, addr) && new == spec_mem_bytes_le(self.init(), addr),
        }
    }

    pub open spec fn rollover(self, h: SysHistory) -> bool {
        forall|b: Scene| #[trigger]
            self.successor(b) ==> {
                &&& b.clean()
                &&& forall|x: Cell|
                    x is Flag && x.valid(self.n()) ==> #[trigger] self.carried(h, b, x)
            }
    }
}

proof fn untouched(s: History, x: Cell)
    requires
        s.valid(),
        x.valid(s.a.n()),
        x is Flag,
        x->Flag_0 == x->Flag_1 || x->Flag_2 != s.a.plan.epoch.slot,
    ensures
        unchanged(s.h(), x.addr(&s.a.layout)),
{
    let h = s.h();
    let addr = x.addr(&s.a.layout);
    assert forall|w: SysLoc| present(h, w) implies {
        let e = (#[trigger] access(h, w)).event;
        e.is_write ==> e.addr + e.width <= addr || addr + 4 <= e.addr
    } by {
        let e = access(h, w).event;
        if e.is_write && e.addr + e.width > addr && addr + 4 > e.addr {
            lookup(s, w);
            lemma_distinct(&s.a.layout, x, s.cell(w));
            assert(s.op(w) is Publish);
        }
    }
}

proof fn carry(s: History, b: Scene, x: Cell)
    requires
        s.valid(),
        s.a.delivered(s.h()),
        s.a.successor(b),
        x.valid(s.a.n()),
        x is Flag,
    ensures
        s.a.carried(s.h(), b, x),
{
    let a = s.a;
    lemma_image(a, x);
    lemma_image(b, x);
    if let Cell::Flag(q, c, slot) = x {
        if q != c && slot == a.plan.epoch.slot {
            positions(s, c, q, 3);
            let w = a.releases()(c as nat, q as nat);
            assert(s.rel(c, q) == w);
            assert(s.acq(q, c, 3) == a.polls()(q as nat, c as nat)[3]);
            assert(unique_epoch_release(s.h(), c, x.addr(&a.layout), a.plan.epoch.word as int, w));
            assert(b.initial(x) == a.plan.epoch.word);
        } else {
            untouched(s, x);
            assert(a.initial(x) == b.initial(x));
        }
    }
}

pub proof fn rollover(s: History)
    requires
        s.valid(),
        s.a.delivered(s.h()),
    ensures
        s.a.rollover(s.h()),
{
    let a = s.a;
    assert forall|b: Scene| #[trigger] a.successor(b) implies {
        &&& b.clean()
        &&& forall|x: Cell| x is Flag && x.valid(a.n()) ==> #[trigger] a.carried(s.h(), b, x)
    } by {
        super::delivery::clean(b);
        assert forall|x: Cell| x is Flag && x.valid(a.n()) implies #[trigger] a.carried(
            s.h(),
            b,
            x,
        ) by {
            carry(s, b, x);
        }
    }
}

} // verus!
