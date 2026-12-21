//! Disjoint, exact coverage of closed integer intervals. The proof uses
//! an exclusive mathematical endpoint so even u64::MAX has a successor.
use super::*;
use vstd::prelude::*;

verus! {

pub open spec fn hit(b: Bucket, x: int) -> bool {
    b.min <= x <= b.max
}

pub open spec fn unique(bs: Seq<Bucket>, n: int, x: int, i: int) -> bool {
    &&& 0 <= i < n
    &&& hit(bs[i], x)
    &&& forall|j: int| 0 <= j < n && hit(#[trigger] bs[j], x) ==> j == i
}

pub open spec fn covered(bs: Seq<Bucket>, n: int, x: int) -> bool {
    exists|i: int| #[trigger] unique(bs, n, x, i)
}

pub open spec fn cover(bs: Seq<Bucket>, n: int, last: int) -> bool {
    &&& 0 <= last
    &&& 0 <= n <= bs.len()
    &&& forall|i: int| 0 <= i < n ==> 1 <= (#[trigger] bs[i]).min <= bs[i].max <= last
    &&& forall|x: int| 1 <= x <= last ==> #[trigger] covered(bs, n, x)
}

proof fn extend(bs: Seq<Bucket>, n: int, last: int)
    requires
        cover(bs, n, last),
        0 <= n < bs.len(),
        last + 1 == bs[n].min <= bs[n].max,
    ensures
        cover(bs, n + 1, bs[n].max as int),
{
    assert forall|x: int| 1 <= x <= bs[n].max implies #[trigger] covered(bs, n + 1, x) by {
        if x <= last {
            assert(covered(bs, n, x));
            let i = choose|i: int| unique(bs, n, x, i);
            assert forall|j: int| 0 <= j < n + 1 && hit(#[trigger] bs[j], x) implies j == i by {
                if j == n {
                    assert(!hit(bs[n], x));
                }
            };
            assert(unique(bs, n + 1, x, i));
        } else {
            assert forall|j: int| 0 <= j < n + 1 && hit(#[trigger] bs[j], x) implies j == n by {
                if j < n {
                    assert(bs[j].max <= last);
                }
            };
            assert(unique(bs, n + 1, x, n));
        }
    };
}

pub(super) fn check(bs: &Vec<Bucket>, max: u64) -> (res: Result<(), Issue>)
    ensures
        res is Ok ==> max > 0 && cover(bs@, bs@.len() as int, max as int),
{
    if max == 0 {
        return Err(Issue::InvalidAxis);
    }
    let mut last = 0u64;
    let mut i = 0usize;
    while i < bs.len()
        invariant
            cover(bs@, i as int, last as int),
            last <= max,
        decreases bs.len() - i,
    {
        let b = &bs[i];
        if b.min == 0 || b.max > max || b.min > b.max {
            return Err(Issue::OutOfDomain { bucket: i });
        }
        if b.min <= last {
            return Err(Issue::Conflict { bucket: i });
        }
        if b.min - 1 != last {
            return Err(Issue::Gap { bucket: i });
        }
        proof {
            extend(bs@, i as int, last as int);
        }
        last = b.max;
        i += 1;
    }
    if last != max {
        return Err(Issue::Gap { bucket: i });
    }
    Ok(())
}

} // verus!
