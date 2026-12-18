//! Row visibility over physical attempts, independent of any replay order.
use super::*;

verus! {

/// Select the last store before the reader's generation without filtering
/// by publication. Even an identical overwrite displaces an older store.
pub open spec fn last_writer(hs: Seq<History>, a: u32, r: Site, w: Site) -> bool {
    &&& attempted(hs, a, w) && writes(hs, w) && w.generation < r.generation
    &&& forall|t: Site| #[trigger]
        attempted(hs, a, t) && writes(hs, t) && t.generation < r.generation && t != w
            ==> t.generation < w.generation
}

pub open spec fn visible(hs: Seq<History>, a: u32, s: Site) -> bool {
    &&& attempted(hs, a, s)
    &&& forall|t: Site| #[trigger]
        attempted(hs, a, t) && t != s && (writes(hs, s) || writes(hs, t)) ==> t.generation
            != s.generation
    &&& if writes(hs, s) {
        forall|r: Site| #[trigger]
            attempted(hs, a, r) && r.generation < s.generation && issue(op(hs, r)) ==> finished(
                hs,
                r,
            )
    } else {
        &&& op(hs, s) is LdMatrixX4B16 || issue(op(hs, s))
        &&& exists|w: Site| #[trigger]
            last_writer(hs, a, s, w) && (issue(op(hs, s)) ==> published(hs, w))
    }
}

pub open spec fn ordered_rows(hs: Seq<History>) -> bool {
    forall|a: u32, s: Site| #[trigger] attempted(hs, a, s) ==> a % 16 == 0 && visible(hs, a, s)
}

/// Safety constrains only the listed events. Coverage lets us compare each
/// physical attempt with any occurrence of `s`, including aliased reads.
pub proof fn lemma_visible(hs: Seq<History>, a: u32, events: Seq<Site>, s: Site)
    requires
        safe(hs, a, events),
        forall|t: Site| #[trigger] attempted(hs, a, t) ==> events.contains(t),
        attempted(hs, a, s),
    ensures
        visible(hs, a, s),
{
    let i = choose|i: int| 0 <= i < events.len() && events[i] == s;
    let past = events.take(i);
    assert(ordered(hs, past, s));
    // Whenever either side writes, prefix ordering forces strictly increasing
    // generations. In particular every older conflicting site is in `past`.
    assert forall|t: Site| #[trigger]
        attempted(hs, a, t) && t != s && (writes(hs, s) || writes(hs, t)) implies {
        &&& t.generation != s.generation
        &&& t.generation < s.generation ==> past.contains(t)
        &&& writes(hs, s) && t.generation < s.generation && issue(op(hs, t)) ==> finished(hs, t)
    } by {
        let j = choose|j: int| 0 <= j < events.len() && events[j] == t;
        if j < i {
            assert(past[j] == t);
        } else {
            assert(ordered(hs, events.take(j), t));
            assert(events.take(j)[i] == s);
        }
    }
    if !writes(hs, s) {
        let w = choose|w: Site| source(hs, past, s, w);
        let k = choose|k: int|
            0 <= k < past.len() && #[trigger] past[k] == w && forall|j: int|
                k < j < past.len() ==> !writes(hs, #[trigger] past[j]);
        assert(events[k] == w);
        assert(ordered(hs, events.take(k), w));
        assert forall|t: Site| #[trigger]
            attempted(hs, a, t) && writes(hs, t) && t.generation < s.generation && t
                != w implies t.generation < w.generation by {
            assert(past.contains(t));
            let j = choose|j: int| 0 <= j < past.len() && past[j] == t;
            assert(j < k);
            assert(events.take(k)[j] == t);
        }
        assert(last_writer(hs, a, s, w));
    }
}

} // verus!
