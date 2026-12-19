//! Verified proof lemmas for `warp_retirement` declarative specifications.
pub mod retirement {
    use verikernel_model::ir::*;
    use verikernel_model::warp::retirement::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_push(h: Seq<KernelInst>, op: KernelInst)
    ensures
        commits(h.push(op)) == commits(h) + if op is WgmmaCommitGroup {
            1nat
        } else {
            0nat
        },
        h.push(op).take(h.len() as int) == h,
{
    assert(h.push(op).drop_last() =~= h);
    assert(h.push(op).take(h.len() as int) =~= h);
}

/// The entire open batch shares the ordinal of the next commit. Once
/// committed, the interval counts its group and all younger groups.
pub proof fn lemma_group(h: Seq<KernelInst>, i: int)
    requires
        issued(h, i),
    ensures
        commits(h) + 1 == ticket(h, i) + commits(h.subrange(i + 1, h.len() as int)),
        open_issue(h, i) <==> ticket(h, i) == commits(h) + 1,
    decreases h.len(),
{
    let p = h.drop_last();
    let tail = h.subrange(i + 1, h.len() as int);
    if i == h.len() - 1 {
        assert(h.take(i) =~= p);
        assert(tail.len() == 0);
        assert(h.last() == h[i]);
    } else {
        assert(p[i] == h[i]);
        lemma_group(p, i);
        assert(p.take(i) =~= h.take(i));
        assert(tail.drop_last() =~= p.subrange(i + 1, p.len() as int));
        assert(tail.last() == h.last());
    }
}

/// Past wait witnesses cannot change as the group history grows.
pub proof fn lemma_extend(h: Seq<KernelInst>, i: int, op: KernelInst)
    requires
        issued(h, i),
        valid_wait(op),
    ensures
        issued(h.push(op), i),
        ticket(h.push(op), i) == ticket(h, i),
        guaranteed(h.push(op), i) <==> guaranteed(h, i) || match op {
            KernelInst::WgmmaWaitGroup { max_pending } => ticket(h, i) + max_pending <= commits(h),
            _ => false,
        },
{
    let next = h.push(op);
    let end = h.len() as int;
    assert(next.take(i) =~= h.take(i));
    assert forall|w: int| i < w < end implies (#[trigger] covers(next, i, w) <==> covers(
        h,
        i,
        w,
    )) by {
        assert(next.subrange(i + 1, w) =~= h.subrange(i + 1, w));
    }
    assert(guaranteed(next, i) <==> guaranteed(h, i) || covers(next, i, end)) by {
        if guaranteed(next, i) {
            let w = choose|w: int| covers(next, i, w);
            if w < end {
                assert(covers(h, i, w));
            }
        }
        if guaranteed(h, i) {
            let w = choose|w: int| covers(h, i, w);
            assert(covers(next, i, w));
        }
    }
    assert(next.subrange(i + 1, end) =~= h.subrange(i + 1, end));
    lemma_group(h, i);
}

pub proof fn lemma_register_order(h: Seq<KernelInst>, op: KernelInst)
    requires
        register_order(h),
        ordered_next(h, op),
    ensures
        register_order(h.push(op)),
{
    let p = h.push(op);
    assert forall|j: int| 0 <= j < p.len() implies ordered_next(p.take(j), #[trigger] p[j]) by {
        if j < h.len() {
            assert(p.take(j) =~= h.take(j));
            assert(p[j] == h[j]);
        } else {
            assert(p.take(j) =~= h);
        }
    }
}

} // verus!
}

pub mod proxy {
    use verikernel_model::ir::*;
    use verikernel_model::satisfaction::grouped::barrier;
    use verikernel_model::warp::retirement::proxy::*;
    use verikernel_model::warp::retirement::*;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_append(hs: Seq<History>, a: u32, past: Seq<Site>, s: Site, w: Site)
    requires
        safe(hs, a, past),
        attempted(hs, a, s),
        ordered(hs, past, s),
        if writes(hs, s) {
            w == s
        } else {
            latest(hs, past, w)
        },
    ensures
        safe(hs, a, past.push(s)),
        latest(hs, past.push(s), w),
{
    let next = past.push(s);
    let end = past.len() as int;
    assert forall|i: int| 0 <= i < next.len() implies {
        let p = #[trigger] next[i];
        &&& attempted(hs, a, p) && ordered(hs, next.take(i), p)
    } by {
        if i < end {
            assert(next[i] == past[i]);
            assert(next.take(i) =~= past.take(i));
        } else {
            assert(next.take(i) =~= past);
        }
    }
    let i = if writes(hs, s) {
        end
    } else {
        choose|i: int|
            0 <= i < past.len() && #[trigger] past[i] == w && forall|j: int|
                i < j < past.len() ==> !writes(hs, #[trigger] past[j])
    };
    assert(next[i] == w);
    assert forall|j: int| i < j < next.len() implies !writes(hs, #[trigger] next[j]) by {
        if j < end {
            assert(next[j] == past[j]);
        }
    }
}

} // verus!
}

pub mod visibility {
    use verikernel_model::ir::*;
    use verikernel_model::satisfaction::grouped::barrier;
    use verikernel_model::warp::retirement::proxy::visibility::*;
    use verikernel_model::warp::retirement::proxy::*;
    use verikernel_model::warp::retirement::*;
    use vstd::prelude::*;

    verus! {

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
}
