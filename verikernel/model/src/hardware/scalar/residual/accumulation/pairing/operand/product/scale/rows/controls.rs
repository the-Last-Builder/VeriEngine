//! Wrong physical coordinates are observable even if all the words agree.
use super::*;

verus! {

// A different query row (including a different head), another KV group,
// or a skipped/repeated key cannot supply even one feature of this slot.
proof fn wrong_source(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    p: Pass,
    j: int,
    d: int,
    query: int,
    group: int,
    key: int,
)
    requires
        r.bound(e),
        row.width == 128,
        0 <= j < row.time,
        0 <= d < 128,
        0 <= key < row.time,
        ({
            let t = p.sweeps[j].terms[d];
            ||| query != row.query() && live::original(
                r,
                e,
                t.left.at,
                Cell { buf: b.q, index: query * 128 + d },
            )
            ||| (group != row.group() || key != j) && live::original(
                r,
                e,
                t.right.at,
                Cell { buf: b.k, index: (group * row.time + key) * 128 + d },
            )
        }),
    ensures
        !p.wired(r, e, row, b),
{
    hide(Run::bound);
    hide(live::original);
    hide(trace::path);
    hide(trace::clear);
    hide(linked);
    hide(Term::linked);
    if p.wired(r, e, row, b) {
        let t = p.sweeps[j].terms[d];
        let q = Cell { buf: b.q, index: query * 128 + d };
        if query != row.query() && live::original(r, e, t.left.at, q) {
            input::lemma_distinct(r, e, input::cell(b.query(row), d), q, t.left.at, t.left.at);
        } else {
            let k = Cell { buf: b.k, index: (group * row.time + key) * 128 + d };
            assert(group * row.time + key != row.group() * row.time + j) by (nonlinear_arith)
                requires
                    group != row.group() || key != j,
                    0 <= key < row.time,
                    0 <= j < row.time,
            ;
            input::lemma_distinct(r, e, input::cell(b.key(row, j), d), k, t.right.at, t.right.at);
        }
    }
}

proof fn missing_or_reversed(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    p: Pass,
    q: Pass,
    i: int,
    j: int,
)
    requires
        0 <= i <= j < row.time,
    ensures
        p.sweeps.len() < row.time || p.results.len() < row.time ==> !p.wired(r, e, row, b),
        p.sweeps[j].terms.len() < 128 ==> !p.wired(r, e, row, b),
        i < j && p.results[i].at >= p.results[j].at ==> !p.wired(r, e, row, b),
        p.results[j].at >= q.results[i].at ==> !(p.wired(r, e, row, b) && q.wired(r, e, row, b)
            && p.before(q)),
{
    hide(Sweep::wired);
    hide(linked);
    if p.wired(r, e, row, b) {
        assert(i < j ==> p.results[i].at < p.sweeps[j].seed.at);
        if q.wired(r, e, row, b) && p.before(q) {
            assert(p.results[j].at < q.sweeps[i].seed.at);
        }
    }
}

proof fn diagonal(r: Run, row: grouped::Row, p: Pass, mask: Seq<bool>)
    requires
        row.legal(),
        !mask[row.i()] || mask.len() != row.time,
    ensures
        mask != p.shift(r, row).active,
{
    grouped::lemma_domains(row, 0, 0);
    assert(p.shift(r, row).active[row.i()]);
}

} // verus!
