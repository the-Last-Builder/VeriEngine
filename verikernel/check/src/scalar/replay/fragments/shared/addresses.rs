//! A relative key names an entire row or nothing. Distinct keys cannot
//! collide through relocation, even if the placement permutes regions.
use super::*;
use crate::model_proofs::launch_placement::placement::*;
use verikernel_model::launch::{placement::*, CoreLaunch};
use verikernel_model::warp::matrix::*;

verus! {

pub open spec fn valid(l: &CoreLaunch, p: Placement, key: Key) -> bool {
    let r = binding(l, p, key.0);
    &&& r is Some && key.1 % 16 == 0 && key.1 + 16 <= r->Some_0.bytes
}

pub open spec fn base(l: &CoreLaunch, p: Placement, key: Key) -> int {
    binding(l, p, key.0)->Some_0.base + key.1
}

pub open spec fn addrs(l: &CoreLaunch, p: Placement, keys: Seq<Key>) -> Seq<int> {
    Seq::new(keys.len(), |i: int| base(l, p, keys[i]))
}

pub open spec fn located(l: &CoreLaunch, p: Placement, keys: Seq<Key>) -> bool {
    &&& keys.len() == 32
    &&& forall|i: int| 0 <= i < 32 ==> valid(l, p, #[trigger] keys[i])
}

pub proof fn lemma_base(l: &CoreLaunch, p: Placement, key: Key)
    requires
        valid(l, p, key),
    ensures
        0 <= base(l, p, key),
        base(l, p, key) % 16 == 0,
        base(l, p, key) + 16 <= 4294967296,
{
    let r = binding(l, p, key.0)->Some_0;
    lemma_bound_region(l, p, key.0, r);
}

pub proof fn lemma_distinct(l: &CoreLaunch, p: Placement, a: Key, b: Key)
    requires
        valid(l, p, a),
        valid(l, p, b),
        a != b,
    ensures
        base(l, p, a) + 16 <= base(l, p, b) || base(l, p, b) + 16 <= base(l, p, a),
{
    if a.0 != b.0 {
        lemma_disjoint(l, p, a.0, b.0, binding(l, p, a.0)->Some_0, binding(l, p, b.0)->Some_0);
    }
}

pub proof fn lemma_half(l: &CoreLaunch, p: Placement, keys: Seq<Key>, key: Key, col: int)
    requires
        located(l, p, keys),
        valid(l, p, key),
        0 <= col < 8,
    ensures
        footprint(addrs(l, p, keys)).contains(base(l, p, key) + 2 * col) == keys.contains(key),
{
    let x = base(l, p, key) + 2 * col;
    let r = addrs(l, p, keys);
    lemma_base(l, p, key);
    if keys.contains(key) {
        let j = choose|j: int| 0 <= j < keys.len() && #[trigger] keys[j] == key;
        assert(in_row(r, j, x));
    } else if footprint(r).contains(x) {
        let j = choose|j: int| in_row(r, j, x);
        assert(keys[j] != key);
        lemma_distinct(l, p, key, keys[j]);
    }
}

pub proof fn lemma_row(l: &CoreLaunch, p: Placement, keys: Seq<Key>, a: int) -> (i: int)
    requires
        located(l, p, keys),
        footprint(addrs(l, p, keys)).contains(a),
    ensures
        0 <= i < 32,
        0 <= a,
        a % 2 == 0,
        a + 2 <= 4294967296,
        0 <= (a - base(l, p, keys[i])) / 2 < 8,
        a == base(l, p, keys[i]) + 2 * ((a - base(l, p, keys[i])) / 2),
{
    let i = choose|i: int| in_row(addrs(l, p, keys), i, a);
    lemma_base(l, p, keys[i]);
    i
}

} // verus!
