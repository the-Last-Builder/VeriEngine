//! Descriptor operands need not have a warp's provider layout. Each row is
//! read from the incoming image, including aliases within or across operands.
use super::super::exchange;
use super::addresses::*;
use super::*;
use verikernel_model::launch::{placement::Placement, CoreLaunch};
use verikernel_model::satisfaction::grouped::publication::*;
use verimath_check::numerics::affine::Cell;

verus! {

pub open spec fn sampled(
    m: Map<Key, Line>,
    n: Map<Key, Line>,
    keys: Seq<Key>,
    data: Seq<[Float; 8]>,
    k: usize,
) -> bool {
    &&& data.len() == keys.len()
    &&& forall|i: int|
        0 <= i < keys.len() ==> {
            let key = #[trigger] keys[i];
            &&& available(m, key, k, true)
            &&& m.dom().contains(key) && data[i] == m[key].data
            &&& n.get(key) == Some(Line { generation: k, read: true, data: data[i] })
        }
    &&& forall|key: Key| !keys.contains(key) ==> #[trigger] n.get(key) == m.get(key)
}

impl Shared {
    /// A failed operand may leave a prefix marked as read. Discard that replay.
    pub(in crate::scalar::replay) fn gather(&mut self, keys: &[Key], k: usize) -> (out: Option<
        Vec<[Float; 8]>,
    >)
        requires
            old(self).valid(),
        ensures
            final(self).valid(),
            out is Some <==> (forall|i: int|
                0 <= i < keys.len() ==> available(old(self).view(), #[trigger] keys@[i], k, true)),
            out is Some ==> sampled(old(self).view(), final(self).view(), keys@, out->Some_0@, k),
    {
        let ghost m = self.view();
        let mut data = Vec::with_capacity(keys.len());
        while data.len() < keys.len()
            invariant
                self.valid(),
                m == old(self).view(),
                data.len() <= keys.len(),
                sampled(m, self.view(), keys@.take(data.len() as int), data@, k),
            decreases keys.len() - data.len(),
        {
            let i = data.len();
            let key = keys[i];
            let ghost prior = keys@.take(i as int);
            let ghost n = self.view();
            proof {
                if prior.contains(key) {
                    let j = choose|j: int| 0 <= j < prior.len() && #[trigger] prior[j] == key;
                    assert(n.get(key) == Some(Line { generation: k, read: true, data: data@[j] }));
                } else {
                    assert(n.get(key) == m.get(key));
                }
                assert(available(n, key, k, true) == available(m, key, k, true));
            }
            let Some(row) = self.read(key, k) else {
                proof {
                    assert(!available(m, keys@[i as int], k, true));
                }
                return None;
            };
            data.push(row);
            proof {
                assert(keys@.take(data.len() as int) =~= prior.push(key));
                assert forall|j: int| 0 <= j < prior.push(key).len() implies {
                    let a = #[trigger] prior.push(key)[j];
                    &&& available(m, a, k, true)
                    &&& m.dom().contains(a) && data@[j] == m[a].data
                    &&& self.view().get(a) == Some(
                        Line { generation: k, read: true, data: data@[j] },
                    )
                } by {
                    if j < i {
                        assert(prior[j] == prior.push(key)[j]);
                    }
                }
                assert forall|a: Key|
                    !prior.push(key).contains(a) implies #[trigger] self.view().get(a) == m.get(
                    a,
                ) by {
                    assert(prior.push(key)[i as int] == key);
                    if prior.contains(a) {
                        let j = choose|j: int| 0 <= j < prior.len() && #[trigger] prior[j] == a;
                        assert(prior.push(key)[j] == a);
                    }
                    assert(n.get(a) == m.get(a));
                }
            }
        }
        proof {
            assert(keys@.take(data.len() as int) == keys@);
        }
        Some(data)
    }
}

/// Both operands can be sampled against the same history before the caller
/// records the issue. A staged writer at `k` would have excluded this read.
pub proof fn lemma_sampled(
    l: &CoreLaunch,
    p: Placement,
    m: Map<Key, Line>,
    events: Map<Issue, Access>,
    k: usize,
    at: spec_fn(Cell) -> real,
    keys: Seq<Key>,
    n: Map<Key, Line>,
    data: Seq<[Float; 8]>,
)
    requires
        events::represents(l, p, m, events, k, at),
        forall|i: int| 0 <= i < keys.len() ==> valid(l, p, #[trigger] keys[i]),
        sampled(m, n, keys, data, k),
    ensures
        events::represents(l, p, n, events, k, at),
        forall|i: int, col: int|
            0 <= i < keys.len() && 0 <= col < 8 ==> exchange::shared_cell(
                bits(events, k as nat),
                ideals(events, k as nat),
                base(l, p, keys[i]) + 2 * col,
                #[trigger] data[i][col],
                at,
            ),
{
    assert forall|i: int, col: int|
        0 <= i < keys.len() && 0 <= col < 8 implies exchange::shared_cell(
        bits(events, k as nat),
        ideals(events, k as nat),
        base(l, p, keys[i]) + 2 * col,
        #[trigger] data[i][col],
        at,
    ) by {
        let key = keys[i];
        let a = base(l, p, key) + 2 * col;
        assert(events::cell_image(m, events, k, key, col, a, at));
        events::lemma_unchanged(events, k as nat, a);
    }
    assert forall|key: Key, col: int|
        valid(l, p, key) && 0 <= col < 8 implies #[trigger] events::cell_image(
        n,
        events,
        k,
        key,
        col,
        base(l, p, key) + 2 * col,
        at,
    ) by {
        let a = base(l, p, key) + 2 * col;
        assert(events::cell_image(m, events, k, key, col, a, at));
        if keys.contains(key) {
            let i = choose|i: int| 0 <= i < keys.len() && #[trigger] keys[i] == key;
            assert(n.get(key) == Some(Line { generation: k, read: true, data: data[i] }));
        } else {
            assert(n.get(key) == m.get(key));
        }
    }
}

} // verus!
