//! Project only the D words of each member's numerical F-bank preference.
//! A missing or malformed row cannot match a legal joint write; the existing
//! descriptor resolver then selects among all allowed writes, as usual.
use super::*;
use crate::fragments::warpgroup as layout;

verus! {

pub open spec fn row(bank: choices::Request, a: int, d: Seq<RegF32>) -> Seq<(RegF32, u32)> {
    if bank.len() == 32 && (forall|i: int|
        0 <= i < d.len() ==> {
            let id = (#[trigger] d[i]).id as int;
            &&& id < bank[a].len()
            &&& bank[a][id] matches Some(bits) && 0 <= bits <= u32::MAX
        }) {
        Seq::new(d.len(), |i: int| (d[i], bank[a][d[i].id as int]->Some_0 as u32))
    } else {
        Seq::empty()
    }
}

pub open spec fn request(z: Live, g: int, op: KernelInst, q: Requests) -> issue::Request {
    Seq::new(
        128,
        |t: int|
            {
                let h = g + t / 32;
                row(q((h, z.xs[h].group.round)), t % 32, operands::destinations(op))
            },
    )
}

/// Recover every operand position from its physical destination id, even
/// for noncontiguous permutations. Shape and distinctness follow from writes.
proof fn lemma_row(
    l: &CoreLaunch,
    p: Placement,
    x: issue::Image,
    op: KernelInst,
    v: issue::Request,
    t: int,
)
    requires
        issue::defined(l, p, x, op),
        operands::writes(l, p, issue::snapshot(x), op, v),
        0 <= t < 128,
    ensures
        ({
            let y = issue::post(l, p, x, op, v);
            let bank = choices::bank(FlatPtxLine::Inst { inst: op }, y.warps[t / 32]);
            row(bank, t % 32, operands::destinations(op)) == v[t]
        }),
{
    hide(operands::dot);
    hide(issue::ideal);
    hide(issue::defined);
    hide(issue::post);
    let y = issue::post(l, p, x, op, v);
    let d = operands::destinations(op);
    let bank = choices::bank(FlatPtxLine::Inst { inst: op }, y.warps[t / 32]);
    let a = t % 32;
    issue::lemma_frame(l, p, x, op, v, t);
    assert forall|i: int| 0 <= i < d.len() implies {
        let id = (#[trigger] d[i]).id as int;
        &&& id < bank[a].len() && bank[a][id] == Some(v[t][i].1 as int)
        &&& v[t][i].0 == d[i]
    } by {
        layout::lemma_d_coord(operands::width(op), t, i);
        let (r, c) = layout::d_coord(t, i);
        issue::lemma_cell(l, p, x, op, v, r, c);
        assert(spec_current_f(y.warps[t / 32].threads[a], d[i]) == Ok(v[t][i].1 as int));
    }
    assert(row(bank, a, d) =~= v[t]);
}

/// Any stream with the four compatible banks works. The round numbers
/// need not be equal, and no other warp or round constrains this choice.
pub proof fn lemma_request(
    l: &CoreLaunch,
    p: Placement,
    z: Live,
    g: int,
    op: KernelInst,
    v: issue::Request,
    q: Requests,
)
    requires
        0 <= g && g + 4 <= z.xs.len(),
        issue::defined(l, p, image(z, g), op),
        operands::writes(l, p, issue::snapshot(image(z, g)), op, v),
        forall|h: int|
            g <= h < g + 4 ==> #[trigger] q((h, z.xs[h].group.round)) == choices::bank(
                FlatPtxLine::Inst { inst: op },
                issue::post(l, p, image(z, g), op, v).warps[h - g],
            ),
    ensures
        request(z, g, op, q) == v,
{
    hide(row);
    hide(image);
    hide(choices::bank);
    hide(issue::defined);
    hide(issue::post);
    hide(operands::ready);
    assert forall|t: int| 0 <= t < 128 implies #[trigger] request(z, g, op, q)[t] == v[t] by {
        let h = g + t / 32;
        let bank = q((h, z.xs[h].group.round));
        lemma_row(l, p, image(z, g), op, v, t);
        assert(request(z, g, op, q)[t] == row(bank, t % 32, operands::destinations(op)));
    }
    assert(request(z, g, op, q) =~= v);
}

/// Realize an arbitrary joint result while preserving the stream outside
/// the four dynamic keys. The new preferences contain no ideal values.
pub proof fn lemma_onto(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    v: issue::Request,
) -> (r: Requests)
    requires
        warpgroup::ready(b, z.xs, g),
        warpgroup::together(b, g, z.xs[g]),
        bound(l, p, b, z, g),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
        ({
            let op = fetched(b, z.xs[g]);
            let x = image(z, g);
            &&& retirement::issue(op)
            &&& clear(z.seen, z.xs[g].visits.len(), access(l, p, z, g, op).reads, Set::empty())
            &&& issue::defined(l, p, x, op) && operands::writes(l, p, issue::snapshot(x), op, v)
        }),
    ensures
        forall|i: Issue|
            !(g <= i.0 < g + 4 && i.1 == z.xs[i.0].group.round) ==> #[trigger] r(i) == q(i),
        ({
            let op = fetched(b, z.xs[g]);
            let y = issue::post(l, p, image(z, g), op, v);
            &&& request(z, g, op, r) == v
            &&& service(l, p, b, r, z, g) == Some(
                advance(z, g, y.warps, Some(access(l, p, z, g, op))),
            )
        }),
{
    hide(warpgroup::together);
    hide(bound);
    hide(image);
    hide(choices::bank);
    hide(operands::writes);
    hide(issue::defined);
    hide(issue::response);
    hide(issue::post);
    hide(request);
    hide(service);
    hide(access);
    hide(advance);
    hide(clear);
    let op = fetched(b, z.xs[g]);
    let x = image(z, g);
    let y = issue::post(l, p, x, op, v);
    let r = |i: Issue|
        if g <= i.0 < g + 4 && i.1 == z.xs[i.0].group.round {
            choices::bank(FlatPtxLine::Inst { inst: op }, y.warps[i.0 - g])
        } else {
            q(i)
        };
    lemma_request(l, p, z, g, op, v, r);
    issue::lemma_exact(l, p, x, op, v);
    lemma_issue(l, p, b, r, z, g, y);
    r
}

} // verus!
