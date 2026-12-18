//! Inversion on the actual serviced fetch, including the dynamic event key
//! and the paired physical and ideal halves from older releases.
use super::*;

verus! {

pub proof fn lemma_selection(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
    ensures
        warpgroup::ready(b, z.xs, g) && handles(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        ({
            let op = fetched(b, z.xs[g]);
            let n = warpgroup::width(b, z.xs, g);
            &&& retirement::valid_wait(op)
            &&& 0 <= g && g + n <= z.xs.len()
            &&& if op is FenceProxyAsyncSharedCta {
                n == 1
            } else {
                n == 4 && warpgroup::leader(g) == g && warpgroup::collective(op)
            }
            &&& !retirement::issue(op) ==> u == control(b, z, g)
            &&& forall|h: int|
                g <= h < g + n ==> {
                    let x = #[trigger] z.xs[h];
                    &&& eligible(b, z.xs, h) && at_work(b, h, x)
                    &&& warpgroup::site(x) == warpgroup::site(z.xs[g]) && fetched(b, x) == op
                }
        }),
{
    hide(at_work);
    hide(bound);
    hide(control);
    hide(image);
    hide(access);
    hide(advance);
    hide(clear);
    hide(banks::request);
    hide(operands::addressable);
    hide(issue::response);
    let n = warpgroup::width(b, z.xs, g);
    assert forall|h: int| g <= h < g + n implies {
        let x = #[trigger] z.xs[h];
        &&& eligible(b, z.xs, h) && at_work(b, h, x)
        &&& warpgroup::site(x) == warpgroup::site(z.xs[g]) && fetched(b, x) == fetched(b, z.xs[g])
    } by {
        if h != g {
            assert(warpgroup::together(b, h, z.xs[h]));
        }
    }
}

/// One new read-only event on issue, none on controls. An ordered prefix
/// stays separated, and the released image cannot change under this step.
pub proof fn lemma_event(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
    ensures
        ({
            let op = fetched(b, z.xs[g]);
            let k = z.xs[g].visits.len();
            let i = (g, z.xs[g].group.round);
            &&& if retirement::issue(op) {
                let e = access(l, p, z, g, op);
                &&& !z.seen.dom().contains(i) && u.seen == z.seen.insert(i, e)
                &&& clear(z.seen, k, e.reads, Set::empty())
                &&& e.reads.subset_of(bits(z.seen, k).dom())
            } else {
                u.seen == z.seen
            }
            &&& separated(z.seen) ==> separated(u.seen) && bits(u.seen, k) == bits(z.seen, k)
                && ideals(u.seen, k) == ideals(z.seen, k)
        }),
{
    hide(service);
    hide(warpgroup::ready);
    hide(handles);
    hide(bound);
    hide(at_work);
    hide(operands::footprint);
    hide(operands::writes);
    hide(operands::addressable);
    hide(issue::response);
    hide(issue::post);
    hide(banks::request);
    hide(clear);
    hide(separated);
    hide(bits);
    hide(ideals);
    let op = fetched(b, z.xs[g]);
    if retirement::issue(op) {
        lemma_extract(l, p, b, q, z, g, u);
        let e = access(l, p, z, g, op);
        let i = (g, z.xs[g].group.round);
        assert(u.seen == z.seen.insert(i, e));
        if separated(z.seen) {
            assert(e.writes.dom() =~= Set::<int>::empty());
            lemma_add(z.seen, i, e);
            lemma_images(z.seen, u.seen, e.generation);
        }
    } else {
        lemma_selection(l, p, b, q, z, g, u);
    }
}

pub proof fn lemma_read(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    a: int,
) -> (i: Issue)
    requires
        service(l, p, b, q, z, g) == Some(u),
        retirement::issue(fetched(b, z.xs[g])),
        separated(z.seen),
        u.seen[(g, z.xs[g].group.round)].reads.contains(a),
    ensures
        ({
            let k = z.xs[g].visits.len();
            let x = image(z, g);
            &&& source(z.seen, k, a) == Some(i) && latest(z.seen, k, a, i)
            &&& z.seen[i].generation < k
            &&& released(
                b,
                z.xs,
                z.seen[i].generation as int,
                z.xs[g].visits[z.seen[i].generation as int],
            )
            &&& x.shared.get(a) == Some(z.seen[i].writes[a].0)
            &&& x.values.get(a) == Some(z.seen[i].writes[a].1)
        }),
{
    hide(service);
    hide(separated);
    hide(access);
    hide(clear);
    hide(at_work);
    hide(bound);
    hide(released);
    lemma_selection(l, p, b, q, z, g, u);
    lemma_event(l, p, b, q, z, g, u);
    let k = z.xs[g].visits.len();
    assert(bits(z.seen, k).dom().contains(a));
    lemma_source(z.seen, k, a);
    source(z.seen, k, a)->Some_0
}

/// The same lane-local frame for any warp and lane, including nonmembers.
/// Only an actual issue can change F words and their ideal overrides.
pub proof fn lemma_frame(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    h: int,
    a: int,
)
    requires
        service(l, p, b, q, z, g) == Some(u),
        0 <= h < z.xs.len(),
        0 <= a < 32,
    ensures
        u.xs.len() == z.xs.len() && u.views == z.views,
        ({
            let x = z.xs[h];
            let y = u.xs[h];
            let op = fetched(b, z.xs[g]);
            &&& y.visits == x.visits && y.group.status == x.group.status
            &&& if g <= h < g + warpgroup::width(b, z.xs, g) {
                let w = x.group.warp;
                let v = y.group.warp;
                let s = w.threads[a];
                let t = v.threads[a];
                &&& y.group.round == x.group.round + 1 && y.group.status is Ready
                &&& s.pc == z.xs[g].group.warp.threads[0].pc < b.lines.len()
                &&& b.lines[s.pc as int] == (FlatPtxLine::Inst { inst: op })
                &&& rounds::full(v) && v.traces == w.traces && v.ideals[a].words
                    == w.ideals[a].words
                &&& spec_state_well_formed(t) && spec_same_register_shape(s, t)
                &&& t.pc == s.pc + 1 && t.scalar_ordinal == s.scalar_ordinal && t.mem == s.mem
                &&& t.h == s.h && t.r == s.r && t.rd == s.rd && t.p == s.p
                &&& !retirement::issue(op) ==> t == spec_with_pc(s, s.pc + 1) && v.ideals
                    == w.ideals
                &&& forall|id: int|
                    0 <= id < s.f.len() && (id > u32::MAX || !issue::ids(op).contains(id as u32))
                        ==> #[trigger] t.f[id] == s.f[id]
                &&& forall|id: u32|
                    !issue::ids(op).contains(id) ==> #[trigger] v.ideals[a].regs.get(id)
                        == w.ideals[a].regs.get(id)
            } else {
                y == x
            }
        }),
{
    hide(service);
    hide(warpgroup::ready);
    hide(warpgroup::collective);
    hide(fixed);
    hide(eligible);
    hide(bound);
    hide(access);
    hide(clear);
    hide(operands::writes);
    hide(issue::ids);
    hide(issue::defined);
    hide(issue::response);
    hide(issue::post);
    hide(banks::request);
    hide(bits);
    hide(ideals);
    lemma_selection(l, p, b, q, z, g, u);
    let op = fetched(b, z.xs[g]);
    let n = warpgroup::width(b, z.xs, g);
    if g <= h < g + n {
        let x = z.xs[h];
        assert(at_work(b, h, x));
        assert(x.group.warp.threads[a].pc == x.group.warp.threads[0].pc);
    }
    if retirement::issue(op) {
        let v = lemma_extract(l, p, b, q, z, g, u);
        let j = if g <= h < g + 4 {
            h - g
        } else {
            0int
        };
        issue::lemma_frame(l, p, image(z, g), op, v, 32 * j + a);
        assert((32 * j + a) / 32 == j && (32 * j + a) % 32 == a);
    }
}

} // verus!
