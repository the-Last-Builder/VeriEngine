//! Suffix queries attend through their own position. Two query heads
//! share each physical KV head, with 16 tokens per page.
use verimath::{Axis, CoreDy, Domain, Int, Real, Value, function};

#[derive(Clone, Copy)]
struct Cache<'a> {
    q: Value<'a, Real, 4>,
    k: Value<'a, Real, 4>,
    v: Value<'a, Real, 4>,
    table: Value<'a, Int, 2>,
    seq_lens: Value<'a, Int, 1>,
}

type Index<'a, const R: usize> = Value<'a, Int, R>;
type Float<'a, const R: usize> = Value<'a, Real, R>;

#[derive(Clone, Copy)]
struct Row<'a, const R: usize> {
    cache: Cache<'a>,
    d: Domain<'a, R>,
    b: Index<'a, R>,
    h: Index<'a, R>,
    i: Index<'a, R>,
}

impl<'a, const R: usize> Row<'a, R> {
    fn end(self) -> Index<'a, R> {
        let n = self.cache.seq_lens.gather([self.b]);
        n - self.cache.q.extent(2, self.d) + self.i + self.d.int(1)
    }

    fn kv(self, j: Index<'a, R>, c: Index<'a, R>) -> [Index<'a, R>; 4] {
        let d = self.d;
        let page = self.cache.table.gather([self.b, j.floor_div(d.int(16))]);
        [page, self.h.floor_div(d.int(2)), j.floor_mod(d.int(16)), c]
    }

    fn score(self, j: Index<'a, R>) -> Float<'a, R> {
        let dot = self.d.zero().fold_to(self.d.int(128), |c, acc| {
            let q = self.cache.q.gather([self.b, self.h, self.i, c]);
            acc + q * self.cache.k.gather(self.kv(j, c))
        });
        dot / self.d.dyadic(CoreDy { m: 128, e: 0 }).sqrt()
    }

    fn value(self, j: Index<'a, R>, c: Index<'a, R>) -> Float<'a, R> {
        self.cache.v.gather(self.kv(j, c))
    }

    fn bounds(self) -> (Index<'a, R>, Index<'a, R>) {
        let start = self.d.coord(0) * self.d.int(2048);
        (start, (start + self.d.int(2048)).min(self.end()))
    }

    fn peak(self) -> Float<'a, R> {
        let (lo, hi) = self.bounds();
        let init = self.d.dyadic(CoreDy { m: -16, e: 0 });
        init.fold_range(lo, hi, |j, m| m.max(self.score(j)))
    }

    fn total(self, peak: Float<'a, R>, column: Option<Index<'a, R>>) -> Float<'a, R> {
        let (lo, hi) = self.bounds();
        self.d.zero().fold_range(lo, hi, |j, x| {
            let w = (self.score(j) - peak).exp();
            x + match column {
                Some(c) => w * self.value(j, c),
                None => w,
            }
        })
    }
}

#[function(outputs(out))]
pub fn attention(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
    table: Value<Int, 2>,
    seq_lens: Value<Int, 1>,
    rows: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = rows;
    let cache = Cache {
        q,
        k,
        v,
        table,
        seq_lens,
    };
    let d = q.domain(q.axes());
    let row = Row {
        cache,
        d,
        b: d.coord(0),
        h: d.coord(1),
        i: d.coord(2),
    };
    d.weighted_mean(row.end(), |j| {
        (row.score(j).exp(), row.value(j, d.coord(3)))
    })
}

#[function(outputs(partial, peak, mass))]
pub fn pieces(
    q: Value<Real, 4>,
    k: Value<Real, 4>,
    v: Value<Real, 4>,
    table: Value<Int, 2>,
    seq_lens: Value<Int, 1>,
    rows: Value<Int, 0>,
) -> (Value<Real, 5>, Value<Real, 4>, Value<Real, 4>) {
    let _ = rows;
    let cache = Cache {
        q,
        k,
        v,
        table,
        seq_lens,
    };
    let s = Axis::Const(2);
    let d = q.domain([s, q.axis(0), q.axis(1), q.axis(2), q.axis(3)]);
    let row = Row {
        cache,
        d,
        b: d.coord(1),
        h: d.coord(2),
        i: d.coord(3),
    };
    let partial = row.total(row.peak(), Some(d.coord(4)));
    let d = q.domain([s, q.axis(0), q.axis(1), q.axis(2)]);
    let row = Row {
        cache,
        d,
        b: d.coord(1),
        h: d.coord(2),
        i: d.coord(3),
    };
    let m = row.peak();
    (partial, m, row.total(m, None))
}

#[function(outputs(out))]
pub fn normalize(
    partial: Value<Real, 5>,
    peak: Value<Real, 4>,
    mass: Value<Real, 4>,
    rows: Value<Int, 0>,
) -> Value<Real, 4> {
    let _ = rows;
    let d = partial.domain([
        partial.axis(1),
        partial.axis(2),
        partial.axis(3),
        partial.axis(4),
    ]);
    let (b, h, i, c) = (d.coord(0), d.coord(1), d.coord(2), d.coord(3));
    let (a, z) = (d.int(0), d.int(1));
    let m0 = peak.gather([a, b, h, i]);
    let m1 = peak.gather([z, b, h, i]);
    let m = m0.max(m1);
    let u = (m0 - m).exp();
    let w = (m1 - m).exp();
    let num = u * partial.gather([a, b, h, i, c]) + w * partial.gather([z, b, h, i, c]);
    let den = u * mass.gather([a, b, h, i]) + w * mass.gather([z, b, h, i]);
    num / den
}
