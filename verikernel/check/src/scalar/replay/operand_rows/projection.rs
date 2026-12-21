//! Relate the actual attempted half addresses to the replay's relative rows.
//! Only the set of physical starts forgets repeated occurrences.
use super::*;
use fragments::shared::addresses;
use verikernel_model::satisfaction::grouped::publication::*;
use verikernel_model::warp::matrix;

verus! {

pub(in crate::scalar::replay) open spec fn physical(l: &CoreLaunch, p: Placement, key: Key) -> u32 {
    base(l, p, key) as u32
}

pub(in crate::scalar::replay) proof fn lemma_injective(l: &CoreLaunch, p: Placement, a: Key, b: Key)
    requires
        valid(l, p, a),
        valid(l, p, b),
    ensures
        physical(l, p, a) == physical(l, p, b) <==> a == b,
{
    lemma_base(l, p, a);
    lemma_base(l, p, b);
    if a != b {
        lemma_distinct(l, p, a, b);
    }
}

// Extract the actual half even for a partial row. No access means no witness.
proof fn lemma_witness(event: Option<Access>, a: u32) -> (v: int)
    requires
        row_starts(event).contains(a),
    ensures
        event is Some,
        a % 16 == 0,
        a <= v < a + 16,
        event->Some_0.reads.contains(v) || event->Some_0.writes.dom().contains(v),
{
    let e = event->Some_0;
    assert(event == Some(e));
    let touched = e.reads.union(e.writes.dom());
    assert(exists|v: int| #[trigger] touched.contains(v) && a as int <= v < a as int + 16);
    choose|v: int| #[trigger] touched.contains(v) && a as int <= v < a as int + 16
}

// Every reported row has a first half, and every attempted half belongs to
// some reported row. Neither direction assumes that providers are distinct.
proof fn lemma_projection(l: &CoreLaunch, p: Placement, keys: Seq<Key>, e: Access)
    requires
        forall|i: int| 0 <= i < keys.len() ==> valid(l, p, #[trigger] keys[i]),
        forall|i: int|
            0 <= i < keys.len() ==> e.reads.union(e.writes.dom()).contains(
                #[trigger] addrs(l, p, keys)[i],
            ),
        forall|v: int| #[trigger]
            e.reads.union(e.writes.dom()).contains(v) ==> exists|i: int|
                0 <= i < keys.len() && base(l, p, #[trigger] keys[i]) <= v < base(l, p, keys[i])
                    + 16,
    ensures
        forall|a: u32| #[trigger]
            row_starts(Some(e)).contains(a) <==> addrs(l, p, keys).to_set().contains(a as int),
        forall|key: Key|
            valid(l, p, key) ==> (row_starts(Some(e)).contains(#[trigger] physical(l, p, key))
                <==> keys.contains(key)),
{
    hide(binding);
    hide(row_starts);
    let rows = addrs(l, p, keys);
    let touched = e.reads.union(e.writes.dom());
    assert forall|a: u32| #[trigger]
        row_starts(Some(e)).contains(a) <==> rows.to_set().contains(a as int) by {
        if row_starts(Some(e)).contains(a) {
            let v = lemma_witness(Some(e), a);
            assert(touched.contains(v));
            let i = choose|i: int|
                0 <= i < keys.len() && base(l, p, #[trigger] keys[i]) <= v < base(l, p, keys[i])
                    + 16;
            lemma_base(l, p, keys[i]);
            assert(rows[i] == a);
        } else if rows.to_set().contains(a as int) {
            let i = choose|i: int| 0 <= i < rows.len() && #[trigger] rows[i] == a;
            lemma_base(l, p, keys[i]);
            assert(touched.contains(rows[i]));
            assert(row_starts(Some(e)).contains(a)) by {
                reveal(row_starts);
                assert(a % 16 == 0 && a < u32::MAX);
                assert(touched.contains(a as int));
                assert(exists|v: int| #[trigger]
                    touched.contains(v) && a as int <= v < a as int + 16);
            }
        }
    }
    assert forall|key: Key| valid(l, p, key) implies (row_starts(Some(e)).contains(
        #[trigger] physical(l, p, key),
    ) <==> keys.contains(key)) by {
        lemma_base(l, p, key);
        if keys.contains(key) {
            let i = choose|i: int| 0 <= i < keys.len() && #[trigger] keys[i] == key;
            assert(rows[i] == physical(l, p, key));
        } else if row_starts(Some(e)).contains(physical(l, p, key)) {
            let i = choose|i: int| 0 <= i < rows.len() && #[trigger] rows[i] == physical(l, p, key);
            lemma_injective(l, p, key, keys[i]);
        }
    }
}

/// SS contributes both lists, RS only B. Concatenation is ghost-only.
pub(in crate::scalar::replay) proof fn lemma_joint(
    l: &CoreLaunch,
    p: Placement,
    x: Snapshot,
    op: KernelInst,
    r: &Rows,
    e: Access,
)
    requires
        r.exact(l, p, x, op),
        e.reads == footprint(l, p, x, op),
        e.writes.dom() == Set::<int>::empty(),
    ensures
        ({
            let keys = r.a@ + r.b@;
            &&& forall|i: int| 0 <= i < keys.len() ==> valid(l, p, #[trigger] keys[i])
            &&& forall|a: u32| #[trigger]
                row_starts(Some(e)).contains(a) <==> addrs(l, p, keys).to_set().contains(a as int)
            &&& forall|key: Key|
                valid(l, p, key) ==> (row_starts(Some(e)).contains(#[trigger] physical(l, p, key))
                    <==> keys.contains(key))
        }),
{
    hide(footprint);
    let keys = r.a@ + r.b@;
    assert forall|i: int| 0 <= i < keys.len() implies {
        let key = #[trigger] keys[i];
        &&& valid(l, p, key)
        &&& e.reads.contains(base(l, p, key))
    } by {
        let h = base(l, p, keys[i]);
        if i < r.a@.len() {
            assert(r.selects(l, p, i, 0, h));
        } else {
            assert(r.selects(l, p, i - r.a@.len(), 0, h));
        }
        r.lemma_coverage(l, p, x, op, h);
    }
    assert forall|v: int| #[trigger] e.reads.contains(v) implies exists|i: int|
        0 <= i < keys.len() && base(l, p, #[trigger] keys[i]) <= v < base(l, p, keys[i]) + 16 by {
        r.lemma_coverage(l, p, x, op, v);
        let (i, j) = choose|i: int, j: int| r.selects(l, p, i, j, v);
        if 0 <= i < r.a@.len() && v == base(l, p, r.a@[i]) + 2 * j {
            assert(keys[i] == r.a@[i]);
        } else {
            assert(keys[r.a@.len() + i] == r.b@[i]);
        }
    }
    lemma_projection(l, p, keys, e);
}

/// The providers are those returned before the load can overwrite its address.
pub(in crate::scalar::replay) proof fn lemma_matrix(
    l: &CoreLaunch,
    p: Placement,
    keys: Seq<Key>,
    read: bool,
    e: Access,
)
    requires
        located(l, p, keys),
        ({
            let area = matrix::footprint(addrs(l, p, keys));
            (e.reads, e.writes.dom()) == if read {
                (area, Set::empty())
            } else {
                (Set::empty(), area)
            }
        }),
    ensures
        forall|a: u32| #[trigger]
            row_starts(Some(e)).contains(a) <==> addrs(l, p, keys).to_set().contains(a as int),
        forall|key: Key|
            valid(l, p, key) ==> (row_starts(Some(e)).contains(#[trigger] physical(l, p, key))
                <==> keys.contains(key)),
{
    let touched = e.reads.union(e.writes.dom());
    assert(touched =~= matrix::footprint(addrs(l, p, keys)));
    assert forall|i: int| 0 <= i < keys.len() implies touched.contains(
        #[trigger] base(l, p, keys[i]),
    ) by {
        addresses::lemma_half(l, p, keys, keys[i], 0);
        assert(keys.contains(keys[i]));
    }
    assert forall|v: int| #[trigger] touched.contains(v) implies exists|i: int|
        0 <= i < keys.len() && base(l, p, #[trigger] keys[i]) <= v < base(l, p, keys[i]) + 16 by {
        let i = addresses::lemma_row(l, p, keys, v);
        assert(0 <= i < keys.len());
    }
    lemma_projection(l, p, keys, e);
}

} // verus!
