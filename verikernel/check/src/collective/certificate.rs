//! The verdict concerns one complete group. Its quantifiers leave all
//! input words, rounding choices and bounded delivery times free.
use super::agreement::*;
use super::binding::*;
use super::causality::*;
use super::cell::*;
use super::delivery::*;
use super::execution::*;
use super::footprint::*;
use super::geometry::*;
use super::history::*;
use super::image::*;
use super::journal::*;
use super::layout::*;
use super::numeric::*;
use super::profiles::*;
use super::rank::*;
use super::rotation::*;
use super::stamps::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::operational::*;
use verimath_model::opspec::{value::*, Storage};
use vstd::prelude::*;

verus! {

impl Scene {
    pub open spec fn output(self, h: SysHistory, r: int, j: int) -> bool {
        let w = at(r, self.plan.write(r, j));
        let e = access(h, w).event;
        let y = self.result(j);
        &&& present(h, w) && e.is_write && e.addr == Cell::Output(r, j).addr(&self.layout)
        &&& e.width == 2 && e.bytes == half_bytes(y)
        &&& Storage::Bf16.finite(y)
        &&& if self.plan.family is AllGather {
            y == (self.values)(j, j)
        } else {
            abs(Storage::Bf16.decode(y) - ideal(self.column(j), 0, self.n() as nat)) <= budget(
                self.n(),
            )
        }
        &&& if self.plan.family is TwoShotAllReduce && r != j {
            let home = at(j, self.plan.write(j, j));
            let read = at(r, self.plan.read_shard(r, j));
            write_source(h, read, home) && hb(h, 1, no_bars(), home, read)
        } else {
            true
        }
    }

    pub open spec fn sound(self, ranks: Seq<CertifiedRank>) -> bool {
        &&& exists|run: SysExecution| #[trigger] self.completed(ranks, run)
        &&& forall|run: SysExecution| #[trigger]
            self.completed(ranks, run) ==> self.satisfies(ranks, run)
    }

    pub open spec fn satisfies(self, ranks: Seq<CertifiedRank>, run: SysExecution) -> bool {
        &&& self.completed(ranks, run)
        &&& self.delivered(run.h)
        &&& self.rollover(run.h)
        &&& self.bounded_accesses(run.h)
        &&& forall|r: int|
            0 <= r < self.n() ==> {
                let k = #[trigger] ranks[r];
                &&& self.tables(&k.contract(), &k.descriptor(), run.h, r)
                &&& forall|j: int| self.plan.produces(r, j) ==> #[trigger] self.output(run.h, r, j)
            }
    }
}

proof fn output(s: History, r: int, j: int)
    requires
        s.valid(),
        0 <= r < s.a.n(),
        s.a.plan.produces(r, j),
    ensures
        s.a.output(s.h(), r, j),
{
    let p = s.a.plan;
    lemma_result(s.a, j);
    stored(s, r, j);
    lookup(s, s.store(r, j));
    if p.family is TwoShotAllReduce && r != j {
        stored(s, j, j);
        assert(done(p, r, s.logs[r], j));
        assert(recorded(s.logs[r], p.write(r, j), Transfer::Store(j)));
        assert(recorded(s.logs[r], p.read_shard(r, j), Transfer::Gather(j)));
        payload(s, s.store(j, j), at(r, p.read_shard(r, j)));
    }
}

proof fn conclude(s: History, ranks: Seq<CertifiedRank>, run: SysExecution)
    requires
        s.valid(),
        run.h == s.h(),
        s.a.completed(ranks, run),
        verified(ranks, s.a.plan, s.a.layout.target),
    ensures
        s.a.satisfies(ranks, run),
{
    let a = s.a;
    delivery(s, run);
    rollover(s);
    footprint(s);
    buffers(s);
    assert forall|r: int| 0 <= r < a.n() implies {
        let k = #[trigger] ranks[r];
        &&& a.tables(&k.contract(), &k.descriptor(), run.h, r)
        &&& forall|j: int| a.plan.produces(r, j) ==> #[trigger] a.output(run.h, r, j)
    } by {
        let k = ranks[r];
        assert(k.verified(a.plan, r, a.layout.target));
        lemma_tables(a, &k.contract(), &k.descriptor(), run.h, r);
        assert forall|j: int| a.plan.produces(r, j) implies #[trigger] a.output(run.h, r, j) by {
            output(s, r, j);
        }
    }
}

/// Construct a witness and compare every execution against it. The
/// delivery premise concerns stamps only. Program order, single-writer
/// ownership, the values observed and the numerical bound follow.
pub proof fn realize(a: Scene, ranks: Seq<CertifiedRank>) -> (run: SysExecution)
    requires
        a.valid(),
        verified(ranks, a.plan, a.layout.target),
    ensures
        a.satisfies(ranks, run),
        a.sound(ranks),
{
    let g = Group { a, programs: programs(ranks) };
    assert forall|r: int| 0 <= r < a.n() implies #[trigger] g.thread(r).valid() by {
        assert(ranks[r].verified(a.plan, r, a.layout.target));
    }
    let u = build(g);
    let run = u.run();
    observed(u.history());
    assert forall|r: int| 0 <= r < a.n() implies {
        &&& (#[trigger] run.contexts[r]) == seq![a.context(r)]
        &&& spec_is_terminated(run.lines[r], a.context(r), run.states[r][0].last())
    } by {
        assert(run.contexts[r] =~= seq![a.context(r)]);
        assert(run.states[r][0].last() == u.rows[r].st);
    }
    assert(a.completed(ranks, run));
    assert forall|other: SysExecution| #[trigger] a.completed(ranks, other) implies a.satisfies(
        ranks,
        other,
    ) by {
        let v = compare(u, ranks, other);
        geometry(v);
        agreement(v);
        number_history(v);
        conclude(v.tagged(), ranks, other);
    }
    run
}

pub open spec fn instance(a: Scene, l: &Layout, p: Plan, prior: u32, other: u32) -> bool {
    a.valid() && a.layout == *l && a.plan == p && a.prior == prior && a.other == other
}

pub open spec fn certified(
    l: &Layout,
    p: Plan,
    prior: u32,
    other: u32,
    ranks: Seq<CertifiedRank>,
) -> bool {
    &&& verified(ranks, p, l.target)
    &&& exists|a: Scene| #[trigger] instance(a, l, p, prior, other)
    &&& forall|a: Scene| #[trigger] instance(a, l, p, prior, other) ==> a.sound(ranks)
}

pub proof fn certify(l: &Layout, p: Plan, prior: u32, other: u32, ranks: Seq<CertifiedRank>)
    requires
        l.valid(),
        p.valid(),
        p.world_size == l.world_size,
        prior != p.epoch.word,
        verified(ranks, p, l.target),
    ensures
        certified(l, p, prior, other, ranks),
{
    let zero = Scene {
        layout: *l,
        plan: p,
        prior,
        other,
        background: Map::empty(),
        values: |_, _| 0int,
        delay: |_, _| 3nat,
        choices: |_, _| 0int,
    };
    reveal(vstd::arithmetic::power::pow);
    assert(unit(0)) by (compute);
    assert(instance(zero, l, p, prior, other));
    assert forall|a: Scene| #[trigger] instance(a, l, p, prior, other) implies a.sound(ranks) by {
        realize(a, ranks);
    }
}

} // verus!
