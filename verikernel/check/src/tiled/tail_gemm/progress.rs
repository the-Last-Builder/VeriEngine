//! Transfer a finite continuation from the reference loop. Each step shortens
//! its suffix or advances the scheduled CTA toward the final warpgroup drain.
use super::simulation::*;
use super::step_relation::*;

verus! {

pub open spec fn live(b: Block, r: Ring, x: CtaState) -> bool {
    exists|tail: Seq<CtaState>| #[trigger] b.extension(r, x, tail)
}

pub proof fn prepend(b: Block, r: Ring, x: CtaState, y: CtaState)
    requires
        b.step(r, x, y),
        live(b, r, y),
    ensures
        live(b, r, x),
{
    let tail = choose|s: Seq<CtaState>| #[trigger] b.extension(r, y, s);
    let full = seq![x] + tail;
    assert(full.last() == tail.last());
    assert forall|k: int| 0 <= k && k + 1 < full.len() implies b.step(
        r,
        #[trigger] full[k],
        full[k + 1],
    ) by {
        if k > 0 {
            assert(full[k] == tail[k - 1] && full[k + 1] == tail[k]);
            assert(b.step(r, tail[k - 1], tail[k]));
        }
    }
    assert(b.extension(r, x, full));
}

pub open spec fn safe_path(b: Block, r: Ring, s: Seq<CtaState>) -> bool {
    forall|i: int| 0 <= i < s.len() ==> b.safe(r, #[trigger] s[i])
}

proof fn shorten(b: Block, r: Ring, s: Seq<CtaState>)
    requires
        b.extension(r, s[0], s),
        s.len() >= 2,
        safe_path(b, r, s),
    ensures
        b.step(r, s[0], s[1]),
        b.extension(r, s[1], s.skip(1)),
        safe_path(b, r, s.skip(1)),
{
    let t = s.skip(1);
    assert(t.last() == s.last());
    assert forall|i: int| 0 <= i < t.len() implies b.safe(r, #[trigger] t[i]) by {
        assert(t[i] == s[i + 1]);
    }
    assert forall|i: int| 0 <= i && i + 1 < t.len() implies b.step(
        r,
        #[trigger] t[i],
        t[i + 1],
    ) by {
        assert(t[i] == s[i + 1]);
        assert(b.step(r, s[i + 1], s[i + 2]));
    }
}

pub proof fn continuation(b: Block, d: Change, z: Sync, i: nat, s: Seq<CtaState>)
    requires
        b.ctx.len() == 128,
        d.valid(),
        !d.a.scheduled(),
        d.related(z, i),
        b.extension(d.a, z.x, s),
        safe_path(b, d.a, s),
    ensures
        live(b, d.b, z.y),
    decreases s.len(), d.a.k - i,
{
    let x = z.x;
    let y = z.y;
    if s.len() == 1 {
        assert(s.last() == x);
        z.terminal(d, i);
        assert(b.extension(d.b, y, seq![y]));
        return;
    }
    if d.a.extra(i) {
        z.reverse(d, i);
        let w = d.b.early(y, i);
        d.flip().extra_step(b, z.flip(), i, w);
        let next = z.flip().pair(w, x).renewed();
        next.reverse(d.flip(), i + 1);
        b.group(d.b, y, w, i);
        continuation(b, d, next.flip(), i + 1, s);
        prepend(b, d.b, y, w);
        return;
    }
    shorten(b, d.a, s);
    let u = s[1];
    assert(b.safe(d.a, s[0]));
    reveal(cta_state_safe);
    let m = Move { b, d, z, u, i };
    m.simulate();
    if d.related(z.pair(u, y), i) {
        continuation(b, d, z.pair(u, y), i, s.skip(1));
    } else {
        let p = choose|p: (CtaState, Epoch, nat)| #[trigger] m.follows(p);
        let (v, e, k) = p;
        continuation(b, d, Sync { e, x: u, y: v }, k, s.skip(1));
        prepend(b, d.b, y, v);
    }
}

} // verus!
