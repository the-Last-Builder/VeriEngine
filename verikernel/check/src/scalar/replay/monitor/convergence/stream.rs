//! One copy of the decision stream per physical warpgroup. The first
//! arriving warp extends it. Each peer must match at its own cursor.
use super::*;

verus! {

struct Group {
    decisions: Vec<Decision>,
    positions: [usize; 4],
}

impl Group {
    spec fn valid(&self) -> bool {
        forall|i: int| 0 <= i < 4 ==> #[trigger] self.positions@[i] <= self.decisions@.len()
    }

    spec fn seen(&self, i: int) -> Seq<Decision> {
        self.decisions@.take(self.positions@[i] as int)
    }

    fn record(&mut self, i: usize, e: Decision) -> (ok: bool)
        requires
            old(self).valid(),
            i < 4,
        ensures
            ok ==> {
                &&& final(self).valid()
                &&& forall|j: int|
                    0 <= j < 4 ==> #[trigger] final(self).seen(j) == (if j == i {
                        old(self).seen(j).push(e)
                    } else {
                        old(self).seen(j)
                    })
            },
    {
        let pos = self.positions[i];
        if pos == self.decisions.len() {
            self.decisions.push(e);
            self.positions[i] = self.decisions.len();
        } else {
            let a = self.decisions[pos];
            if a.pc != e.pc || match (a.predicate, e.predicate) {
                (Some(b), Some(c)) => b != c,
                (None, None) => false,
                _ => true,
            } {
                return false;
            }
            self.positions[i] = pos + 1;
        }
        assert forall|j: int| 0 <= j < 4 implies #[trigger] self.seen(j) == (if j == i {
            old(self).seen(j).push(e)
        } else {
            old(self).seen(j)
        }) by {
            if j == i {
                assert(self.seen(j) =~= old(self).seen(j).push(e));
            } else {
                assert(self.seen(j) =~= old(self).seen(j));
            }
        }
        true
    }
}

pub(in crate::scalar::replay::monitor) struct Decisions {
    groups: Vec<Group>,
    warps: usize,
}

impl Decisions {
    pub(in crate::scalar::replay::monitor) closed spec fn valid(&self, n: int) -> bool {
        &&& self.warps == n
        &&& self.groups.len() == (n + 3) / 4
        &&& forall|j: int| 0 <= j < self.groups.len() ==> (#[trigger] self.groups@[j]).valid()
    }

    pub(super) closed spec fn seen(&self, h: int) -> Seq<Decision> {
        self.groups@[h / 4].seen(h % 4)
    }

    pub(super) fn empty(n: usize) -> (out: Self)
        ensures
            out.valid(n as int),
            forall|h: int| 0 <= h < n ==> #[trigger] out.seen(h) == seq![],
    {
        let count = if n % 4 == 0 {
            n / 4
        } else {
            n / 4 + 1
        };
        let mut groups = Vec::<Group>::with_capacity(count);
        while groups.len() < count
            invariant
                groups.len() <= count == (n + 3) / 4,
                forall|j: int|
                    0 <= j < groups.len() ==> {
                        let g = #[trigger] groups@[j];
                        &&& g.valid()
                        &&& g.decisions@.len() == 0
                    },
            decreases count - groups.len(),
        {
            groups.push(Group { decisions: Vec::new(), positions: [0;4] });
        }
        let out = Self { groups, warps: n };
        assert forall|h: int| 0 <= h < n implies #[trigger] out.seen(h) == seq![] by {
            assert(0 <= h / 4 < groups.len());
            assert(groups@[h / 4].positions@[h % 4] == 0);
            assert(out.seen(h) =~= seq![]);
        }
        out
    }

    pub(super) fn record(
        &mut self,
        g: usize,
        n: usize,
        e: Decision,
        Ghost(count): Ghost<int>,
    ) -> (ok: bool)
        requires
            old(self).valid(count),
            g + n <= count,
        ensures
            ok ==> {
                &&& final(self).valid(count)
                &&& forall|h: int|
                    0 <= h < count ==> #[trigger] final(self).seen(h) == (if g <= h < g + n {
                        old(self).seen(h).push(e)
                    } else {
                        old(self).seen(h)
                    })
            },
    {
        let mut i = g;
        while i < g + n
            invariant
                g <= i <= g + n <= self.warps,
                self.valid(old(self).warps as int),
                forall|h: int|
                    0 <= h < self.warps ==> #[trigger] self.seen(h) == (if g <= h < i {
                        old(self).seen(h).push(e)
                    } else {
                        old(self).seen(h)
                    }),
            decreases g + n - i,
        {
            let ghost before = *self;
            if !self.groups[i / 4].record(i % 4, e) {
                return false;
            }
            assert forall|h: int| 0 <= h < self.warps implies #[trigger] self.seen(h) == (if g <= h
                < i + 1 {
                old(self).seen(h).push(e)
            } else {
                old(self).seen(h)
            }) by {
                assert(0 <= h / 4 < self.groups.len());
                assert(h == i <==> h / 4 == i / 4 && h % 4 == i % 4);
                assert(self.seen(h) == if h == i {
                    before.seen(h).push(e)
                } else {
                    before.seen(h)
                });
            }
            i += 1;
        }
        true
    }

    pub(super) proof fn lemma_length(&self, n: int, m: int)
        requires
            self.valid(n),
            self.valid(m),
        ensures
            n == m,
    {
    }

    spec fn same_position(&self, h: int) -> bool {
        let group = self.groups@[h / 4];
        group.positions@[h % 4] == group.positions@[0]
    }

    pub(super) fn agreed(&self, Ghost(count): Ghost<int>) -> (yes: bool)
        requires
            self.valid(count),
        ensures
            yes ==> forall|h: int|
                0 <= h < count ==> #[trigger] self.seen(h) == self.seen(warpgroup::leader(h)),
    {
        let mut h = 0usize;
        while h < self.warps
            invariant
                h <= self.warps,
                self.valid(self.warps as int),
                forall|j: int| 0 <= j < h ==> #[trigger] self.same_position(j),
            decreases self.warps - h,
        {
            let group = &self.groups[h / 4];
            if group.positions[h % 4] != group.positions[0] {
                return false;
            }
            assert(self.same_position(h as int));
            h += 1;
        }
        assert forall|j: int| 0 <= j < count implies #[trigger] self.seen(j) == self.seen(
            warpgroup::leader(j),
        ) by {
            assert(self.same_position(j));
            assert(warpgroup::leader(j) / 4 == j / 4 && warpgroup::leader(j) % 4 == 0);
        }
        true
    }
}

} // verus!
