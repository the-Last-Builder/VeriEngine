//! One decision sequence per participant set, one cursor per warp. The
//! earliest warp extends the sequence. Later arrivals compare at their own
//! cursors even if the leader has already started the next loop iteration.
use super::*;

verus! {

spec fn index(scope: Scope, h: int) -> int {
    match scope {
        Scope::Block => 0,
        Scope::Warpgroup => h / 4,
    }
}

pub(super) struct Series {
    scope: Scope,
    lists: Vec<Vec<Decision>>,
    positions: [usize; 32],
    warps: usize,
}

impl Series {
    pub(super) closed spec fn scope(&self) -> Scope {
        self.scope
    }

    pub(super) closed spec fn valid(&self, n: int) -> bool {
        &&& self.warps == n <= 32
        &&& self.lists.len() == (if self.scope() is Block {
            1int
        } else {
            (n + 3) / 4
        })
        &&& forall|j: int|
            0 <= j < n ==> #[trigger] self.positions@[j] <= self.lists@[index(
                self.scope(),
                j,
            )]@.len()
    }

    pub(super) closed spec fn seen(&self, h: int) -> Seq<Decision> {
        self.lists@[index(self.scope(), h)]@.take(self.positions@[h] as int)
    }

    pub(super) fn empty(n: usize, scope: Scope) -> (out: Self)
        requires
            n <= 32,
        ensures
            out.valid(n as int),
            out.scope() == scope,
            forall|h: int| 0 <= h < n ==> #[trigger] out.seen(h) == seq![],
    {
        let count = match scope {
            Scope::Block => 1,
            Scope::Warpgroup => if n % 4 == 0 {
                n / 4
            } else {
                n / 4 + 1
            },
        };
        let mut lists = Vec::<Vec<Decision>>::with_capacity(count);
        while lists.len() < count
            invariant
                lists.len() <= count,
                forall|j: int| 0 <= j < lists.len() ==> (#[trigger] lists@[j])@.len() == 0,
            decreases count - lists.len(),
        {
            lists.push(Vec::new());
        }
        let out = Self { scope, lists, positions: [0;32], warps: n };
        assert forall|h: int| 0 <= h < n implies #[trigger] out.seen(h) == seq![] by {
            assert(0 <= index(scope, h) < lists.len());
            assert(out.seen(h) =~= seq![]);
        }
        out
    }

    fn append(&mut self, i: usize, e: Decision) -> (ok: bool)
        requires
            old(self).valid(old(self).warps as int),
            i < old(self).warps,
        ensures
            ok ==> {
                &&& final(self).scope() == old(self).scope()
                &&& final(self).valid(old(self).warps as int)
                &&& forall|j: int|
                    0 <= j < old(self).warps ==> #[trigger] final(self).seen(j) == (if j == i {
                        old(self).seen(j).push(e)
                    } else {
                        old(self).seen(j)
                    })
            },
    {
        let key = match self.scope {
            Scope::Block => 0,
            Scope::Warpgroup => i / 4,
        };
        let pos = self.positions[i];
        if pos == self.lists[key].len() {
            self.lists[key].push(e);
            self.positions[i] = self.lists[key].len();
        } else {
            let a = self.lists[key][pos];
            if a.pc != e.pc || match (a.predicate, e.predicate) {
                (Some(b), Some(c)) => b != c,
                (None, None) => false,
                _ => true,
            } {
                return false;
            }
            self.positions[i] = pos + 1;
        }
        assert forall|j: int| 0 <= j < self.warps implies #[trigger] self.seen(j) == (if j == i {
            old(self).seen(j).push(e)
        } else {
            old(self).seen(j)
        }) by {
            assert(0 <= index(self.scope(), j) < self.lists.len());
            assert(old(self).positions@[j] <= old(self).lists@[index(self.scope(), j)]@.len());
            if j == i {
                assert(self.seen(j) =~= old(self).seen(j).push(e));
            } else {
                assert(self.seen(j) =~= old(self).seen(j));
            }
        }
        true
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
                &&& final(self).scope() == old(self).scope()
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
                self.scope() == old(self).scope(),
                self.valid(old(self).warps as int),
                forall|h: int|
                    0 <= h < self.warps ==> #[trigger] self.seen(h) == (if g <= h < i {
                        old(self).seen(h).push(e)
                    } else {
                        old(self).seen(h)
                    }),
            decreases g + n - i,
        {
            if !self.append(i, e) {
                return false;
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
        self.positions@[h] == self.positions@[guards::leader(self.scope(), h)]
    }

    pub(super) fn agreed(&self, Ghost(count): Ghost<int>) -> (yes: bool)
        requires
            self.valid(count),
        ensures
            yes ==> forall|h: int|
                0 <= h < count ==> #[trigger] self.seen(h) == self.seen(
                    guards::leader(self.scope(), h),
                ),
    {
        let mut h = 0usize;
        while h < self.warps
            invariant
                h <= self.warps <= 32,
                forall|j: int| 0 <= j < h ==> #[trigger] self.same_position(j),
            decreases self.warps - h,
        {
            let leader = match self.scope {
                Scope::Block => 0,
                Scope::Warpgroup => (h / 4) * 4,
            };
            if self.positions[h] != self.positions[leader] {
                return false;
            }
            assert(self.same_position(h as int));
            h += 1;
        }
        assert forall|j: int| 0 <= j < count implies #[trigger] self.seen(j) == self.seen(
            guards::leader(self.scope(), j),
        ) by {
            assert(self.same_position(j));
            assert(index(self.scope(), guards::leader(self.scope(), j)) == index(self.scope(), j));
        }
        true
    }
}

} // verus!
