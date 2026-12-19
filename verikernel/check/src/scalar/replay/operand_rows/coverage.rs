//! Relate the table to physical attempts seen so far. Only the final prefix
//! has to cover every attempt in the histories used for row safety.
use super::*;
use projection::*;
use retirement::proxy::{
    table::{attempts::*, *},
    Attempt, Error,
};
use verikernel_model::warp::retirement::proxy::*;

verus! {

pub(in crate::scalar::replay) open spec fn row_map(l: &CoreLaunch, p: Placement) -> spec_fn(
    Key,
) -> u32 {
    |k| physical(l, p, k)
}

spec fn tracks(
    l: &CoreLaunch,
    p: Placement,
    past: spec_fn(Key) -> Seq<Site>,
    prefix: Seq<History>,
) -> bool {
    forall|a: u32, s: Site| #[trigger]
        attempted(prefix, a, s) ==> {
            &&& a % 16 == 0
            &&& exists|k: Key| #[trigger]
                valid(l, p, k) && physical(l, p, k) == a && past(k).contains(s)
        }
}

pub(in crate::scalar::replay) closed spec fn covered(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    hs: Seq<History>,
    prefix: Seq<History>,
) -> bool {
    exists|past: spec_fn(Key) -> Seq<Site>, active: Set<Key>| #[trigger]
        t.represents(hs, row_map(l, p), past, active) && tracks(l, p, past, prefix)
}

proof fn unpack(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    hs: Seq<History>,
    prefix: Seq<History>,
) -> (w: (spec_fn(Key) -> Seq<Site>, Set<Key>))
    requires
        covered(l, p, t, hs, prefix),
    ensures
        t.represents(hs, row_map(l, p), w.0, w.1),
        tracks(l, p, w.0, prefix),
{
    choose|past: spec_fn(Key) -> Seq<Site>, active: Set<Key>| #[trigger]
        t.represents(hs, row_map(l, p), past, active) && tracks(l, p, past, prefix)
}

pub(in crate::scalar::replay) proof fn lemma_empty(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    hs: Seq<History>,
    prefix: Seq<History>,
)
    requires
        t.represents(hs, row_map(l, p), empty_past(), Set::empty()),
        forall|a: u32, s: Site| !#[trigger] attempted(prefix, a, s),
    ensures
        covered(l, p, t, hs, prefix),
{
    assert(tracks(l, p, empty_past(), prefix));
}

pub(in crate::scalar::replay) proof fn lemma_subset(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    hs: Seq<History>,
    pre: Seq<History>,
    next: Seq<History>,
)
    requires
        covered(l, p, t, hs, pre),
        forall|a: u32, s: Site| #[trigger] attempted(next, a, s) ==> attempted(pre, a, s),
    ensures
        covered(l, p, t, hs, next),
{
    let (past, active) = unpack(l, p, t, hs, pre);
    assert(tracks(l, p, past, next));
}

/// A successful Table::close with a represented release preserves each past.
pub(in crate::scalar::replay) proof fn lemma_close(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    closed: &Table,
    hs: Seq<History>,
    prefix: Seq<History>,
)
    requires
        covered(l, p, t, hs, prefix),
        forall|past: spec_fn(Key) -> Seq<Site>, active: Set<Key>| #[trigger]
            t.represents(hs, row_map(l, p), past, active) ==> closed.represents(
                hs,
                row_map(l, p),
                past,
                Set::empty(),
            ),
    ensures
        covered(l, p, closed, hs, prefix),
{
    let (past, active) = unpack(l, p, t, hs, prefix);
    assert(closed.represents(hs, row_map(l, p), past, Set::empty()));
}

pub(in crate::scalar::replay) proof fn lemma_ordered(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    hs: Seq<History>,
)
    requires
        covered(l, p, t, hs, hs),
    ensures
        visibility::ordered_rows(hs),
{
    let (past, active) = unpack(l, p, t, hs, hs);
    assert forall|a: u32, s: Site| #[trigger] attempted(hs, a, s) implies a % 16 == 0
        && visibility::visible(hs, a, s) by {
        let k = choose|k: Key| #[trigger]
            valid(l, p, k) && physical(l, p, k) == a && past(k).contains(s);
        t.lemma_key(hs, row_map(l, p), past, active, k);
        assert forall|r: Site| #[trigger] attempted(hs, a, r) implies past(k).contains(r) by {
            let q = choose|q: Key| #[trigger]
                valid(l, p, q) && physical(l, p, q) == a && past(q).contains(r);
            lemma_injective(l, p, k, q);
        }
        crate::model_proofs::warp_retirement::visibility::lemma_visible(hs, a, past(k), s);
    }
}

/// Every supplied key is an actual attempt. Only the attempts added by this
/// step need to be found among the supplied keys, not all future attempts.
pub(in crate::scalar::replay) open spec fn step(
    l: &CoreLaunch,
    p: Placement,
    t: &Table,
    hs: Seq<History>,
    pre: Seq<History>,
    next: Seq<History>,
    event: &Attempt,
    keys: Seq<Key>,
) -> bool {
    let s = event.id();
    &&& covered(l, p, t, hs, pre)
    &&& event.describes(hs[s.warp as int])
    &&& forall|i: int|
        0 <= i < keys.len() ==> {
            let k = #[trigger] keys[i];
            &&& valid(l, p, k)
            &&& attempted(hs, physical(l, p, k), s)
        }
    &&& forall|a: u32, r: Site| #[trigger]
        attempted(next, a, r) ==> attempted(pre, a, r) || (r == s && addrs(
            l,
            p,
            keys,
        ).to_set().contains(a as int))
}

proof fn lemma_extend(
    l: &CoreLaunch,
    p: Placement,
    past: spec_fn(Key) -> Seq<Site>,
    pre: Seq<History>,
    next: Seq<History>,
    s: Site,
    a: Seq<Key>,
    b: Seq<Key>,
)
    requires
        tracks(l, p, past, pre),
        forall|i: int| 0 <= i < (a + b).len() ==> valid(l, p, #[trigger] (a + b)[i]),
        forall|addr: u32, r: Site| #[trigger]
            attempted(next, addr, r) ==> attempted(pre, addr, r) || (r == s && addrs(
                l,
                p,
                a + b,
            ).to_set().contains(addr as int)),
    ensures
        tracks(l, p, project(project(past, a, s), b, s), next),
{
    let mid = project(past, a, s);
    let end = project(mid, b, s);
    let keys = a + b;
    let rows = addrs(l, p, keys);
    assert forall|addr: u32, r: Site| #[trigger] attempted(next, addr, r) implies {
        &&& addr % 16 == 0
        &&& exists|k: Key| #[trigger]
            valid(l, p, k) && physical(l, p, k) == addr && end(k).contains(r)
    } by {
        if attempted(pre, addr, r) {
            let k = choose|k: Key| #[trigger]
                valid(l, p, k) && physical(l, p, k) == addr && past(k).contains(r);
            let j = choose|j: int| 0 <= j < past(k).len() && #[trigger] past(k)[j] == r;
            assert(mid(k)[j] == r);
            assert(end(k)[j] == r);
            assert(end(k).contains(r));
        } else {
            let i = choose|i: int| 0 <= i < rows.len() && #[trigger] rows[i] == addr;
            let k = keys[i];
            lemma_base(l, p, k);
            assert(physical(l, p, k) == addr);
            if i < a.len() {
                assert(a[i] == k);
                vstd::seq_lib::to_multiset_contains(a, k);
                assert(mid(k)[past(k).len() as int] == s);
                assert(end(k)[past(k).len() as int] == s);
            } else {
                assert(b[i - a.len()] == k);
                vstd::seq_lib::to_multiset_contains(b, k);
                assert(end(k)[mid(k).len() as int] == s);
            }
            assert(end(k).contains(r));
        }
    }
}

/// SS passes both slices, RS an empty A, x4 an empty B. Keep aliases in
/// operand order. On either error discard the partially updated table.
pub(in crate::scalar::replay) fn record(
    t: &mut Table,
    event: &Attempt,
    a: &[Key],
    b: &[Key],
) -> (out: Result<(), Error>)
    ensures
        out is Ok ==> forall|
            l: &CoreLaunch,
            p: Placement,
            hs: Seq<History>,
            pre: Seq<History>,
            next: Seq<History>,
        | #[trigger]
            step(l, p, old(t), hs, pre, next, event, a@ + b@) ==> covered(l, p, final(t), hs, next),
{
    t.attempt_rows(a, event)?;
    let ghost middle = *t;
    t.attempt_rows(b, event)?;
    proof {
        assert forall|
            l: &CoreLaunch,
            p: Placement,
            hs: Seq<History>,
            pre: Seq<History>,
            next: Seq<History>,
        | #[trigger]
            step(l, p, old(t), hs, pre, next, event, a@ + b@) implies covered(
            l,
            p,
            t,
            hs,
            next,
        ) by {
            let (past, active) = unpack(l, p, old(t), hs, pre);
            let addr = row_map(l, p);
            let keys = a@ + b@;
            let s = event.id();
            assert forall|i: int| 0 <= i < keys.len() implies addr(#[trigger] keys[i]) % 16
                == 0 by {
                lemma_base(l, p, keys[i]);
            }
            assert(covers(hs, addr, a@, event)) by {
                assert forall|i: int| 0 <= i < a@.len() implies #[trigger] a@[i] == keys[i] by {}
            }
            assert(covers(hs, addr, b@, event)) by {
                assert forall|i: int| 0 <= i < b@.len() implies #[trigger] b@[i] == keys[a@.len()
                    + i] by {}
            }
            let mid = project(past, a@, s);
            let touched = active.union(a@.to_set());
            assert(middle.represents(hs, addr, mid, touched));
            assert(t.represents(hs, addr, project(mid, b@, s), touched.union(b@.to_set())));
            lemma_extend(l, p, past, pre, next, s, a@, b@);
        }
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use retirement::proxy::{Release, Stream};
    use verikernel_model::ir::{KernelInst::*, Reg32, Reg64, RegF32};

    fn issue_and_close(a_start: u32, b_start: u32) -> Result<(), Error> {
        let mut table = Table::empty();
        let mut streams: [Stream; 4] = std::array::from_fn(Stream::empty);
        let stored = std::array::from_fn::<_, 128, _>(|i| (7, 16 * i as u32));
        let store = StMatrixX4B16 {
            addr_r: Reg32 { id: 4 },
            vals_r4: [0, 1, 2, 3].map(|id| Reg32 { id }),
            trans: false,
        };
        for (i, keys) in stored.as_chunks::<32>().0.iter().enumerate() {
            let event = streams[0].advance(i, i, &store).unwrap().unwrap();
            record(&mut table, &event, keys, &[]).unwrap();
        }
        streams[0].advance(4, 4, &FenceProxyAsyncSharedCta).unwrap();
        let ss = WgmmaMmaAsyncSsBf16 {
            d_regs: (0..4).map(|id| RegF32 { id }).collect::<Vec<_>>().into(),
            desc_a: Reg64 { id: 0 },
            desc_b: Reg64 { id: 1 },
            n_dim: 8,
            scale_d: false,
            trans_a: false,
            trans_b: false,
        };
        for stream in &mut streams {
            stream.advance(5, 5, &BarSync).unwrap();
        }
        table
            .close(&Release::check(&streams, 0, 5).unwrap())
            .unwrap();
        for stream in &mut streams {
            stream.advance(6, 6, &WgmmaFence).unwrap();
        }
        let issues = streams
            .each_mut()
            .map(|s| s.advance(7, 7, &ss).unwrap().unwrap());
        let a = std::array::from_fn::<_, 128, _>(|i| (7, 16 * (a_start + i as u32)));
        let b = std::array::from_fn::<_, 16, _>(|i| (7, 16 * (b_start + i as u32)));
        record(&mut table, &issues[0], &a, &b)?;
        for stream in &mut streams {
            stream.advance(8, 8, &BarSync).unwrap();
        }
        table.close(&Release::check(&streams, 1, 8).unwrap())
    }

    #[test]
    fn aliased_operands_still_check_both_last_rows_and_require_retirement() {
        assert_eq!(issue_and_close(0, 112), Err(Error::Pending));
        assert_eq!(issue_and_close(1, 112), Err(Error::MissingWriter));
        assert_eq!(issue_and_close(0, 113), Err(Error::MissingWriter));
    }
}
