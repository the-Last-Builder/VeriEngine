//! One warp per row, packed into CTAs of one or four warps. The Y grid
//! counts complete and partial tiles. Split indices occupy the Z axis.
use super::grid::*;
use vstd::arithmetic::div_mod::*;

verus! {

pub ghost struct Tile {
    pub m: int,
    pub n: int,
    pub splits: int,
    pub height: int,
}

pub ghost struct Point {
    pub split: int,
    pub row: int,
    pub col: int,
}

impl Tile {
    pub open spec fn gx(self) -> int {
        self.n / 32
    }

    pub open spec fn gy(self) -> int {
        (self.m + self.height - 1) / self.height
    }

    pub open spec fn threads(self) -> int {
        self.height * 32
    }

    pub open spec fn count(self) -> int {
        self.gx() * self.gy() * self.splits * self.threads()
    }

    pub open spec fn valid(self) -> bool {
        &&& 1 <= self.m <= 4096
        &&& 32 <= self.n <= 155648 && self.n % 32 == 0
        &&& 1 <= self.splits <= 2
        &&& self.height == 1 || self.height == 4
    }

    pub open spec fn point(self, t: int) -> Point {
        let cta = t / self.threads();
        Point {
            split: cta / (self.gx() * self.gy()),
            row: cta / self.gx() % self.gy() * self.height + t % self.threads() / 32,
            col: cta % self.gx() * 32 + t % 32,
        }
    }

    pub open spec fn contains(self, p: Point) -> bool {
        0 <= p.split < self.splits && 0 <= p.row < self.gy() * self.height && 0 <= p.col < self.n
    }

    pub open spec fn thread(self, p: Point) -> int {
        ((p.split * self.gy() + p.row / self.height) * self.gx() + p.col / 32) * self.threads()
            + p.row % self.height * 32 + p.col % 32
    }

    pub open spec fn prefix(self, s: int) -> Shape {
        if self.splits == 2 {
            seq![s]
        } else {
            seq![]
        }
    }

    pub open spec fn pos(self, p: Point) -> Shape {
        self.prefix(p.split).push(p.row).push(p.col)
    }

    pub open spec fn output(self) -> Shape {
        self.prefix(self.splits).push(self.m).push(self.n)
    }

    pub open spec fn from_pos(self, q: Shape) -> Point {
        if self.splits == 2 {
            Point { split: q[0], row: q[1], col: q[2] }
        } else {
            Point { split: 0, row: q[0], col: q[1] }
        }
    }

    pub open spec fn owner(self, q: Shape) -> int {
        self.thread(self.from_pos(q))
    }
}

pub proof fn radix(n: int, rows: int, width: int)
    requires
        rows > 0,
        width > 0,
        0 <= n < rows * width,
    ensures
        0 <= n / width < rows,
        0 <= n % width < width,
        n == (n / width) * width + n % width,
{
    lemma_fundamental_div_mod(n, width);
    lemma_mod_bound(n, width);
    vstd::arithmetic::mul::lemma_mul_is_commutative(width, n / width);
    assert(0 <= n / width < rows) by (nonlinear_arith)
        requires
            n == (n / width) * width + n % width,
            0 <= n % width < width,
            0 <= n < rows * width,
            width > 0,
    ;
}

pub proof fn flatten(x: int, y: int, rows: int, width: int)
    requires
        0 <= x < rows,
        0 <= y < width,
    ensures
        0 <= x * width + y < rows * width,
        (x * width + y) / width == x,
        (x * width + y) % width == y,
{
    assert(0 <= x * width + y < rows * width) by (nonlinear_arith)
        requires
            0 <= x < rows,
            0 <= y < width,
    ;
    lemma_fundamental_div_mod_converse(x * width + y, width, x, y);
}

pub proof fn tile_limits(h: Tile)
    requires
        h.valid(),
    ensures
        0 < h.gx() <= 4864,
        0 < h.gy() <= 4096,
        h.m <= h.gy() * h.height < h.m + h.height,
        h.gy() * h.height <= 4096,
        h.height == 1 ==> h.gy() * h.height == h.m && h.count() == h.splits * h.m * h.n,
        h.n == h.gx() * 32,
        0 < h.count(),
        h.count() == h.splits * h.gy() * h.gx() * h.threads(),
{
    let a = h.gx();
    let b = h.gy();
    let c = h.splits;
    if h.height == 1 {
        assert(b == h.m && h.threads() == 32);
        assert(b * h.height == b) by (nonlinear_arith)
            requires
                h.height == 1,
        ;
    } else {
        assert(h.height == 4 && h.threads() == 128);
        assert(b * h.height == b * 4) by (nonlinear_arith)
            requires
                h.height == 4,
        ;
        assert(h.m <= b * 4 < h.m + 4 && b * 4 <= 4096);
    }
    assert(0 < a * b * c * h.threads() == c * b * a * h.threads()) by (nonlinear_arith)
        requires
            a > 0,
            b > 0,
            c > 0,
            h.threads() > 0,
    ;
    if h.height == 1 {
        assert(h.count() == c * h.m * h.n) by (nonlinear_arith)
            requires
                h.count() == a * b * c * h.threads(),
                b == h.m,
                h.n == a * 32,
                h.threads() == 32,
        ;
    }
}

proof fn column(t: int, h: Tile)
    requires
        h.valid(),
    ensures
        t % h.threads() % 32 == t % 32,
{
    let w = h.threads();
    let n = t / w;
    lemma_fundamental_div_mod(t, w);
    assert(w * n == 32 * (h.height * n)) by (nonlinear_arith)
        requires
            w == h.height * 32,
    ;
    lemma_mod_multiples_vanish(h.height * n, t % w, 32);
}

/// Every in-bounds point has an owner. Decoding that thread returns
/// the original point, so no two output positions share a writer.
pub proof fn decode(h: Tile, p: Point)
    requires
        h.valid(),
        h.contains(p),
    ensures
        0 <= h.thread(p) < h.count(),
        h.point(h.thread(p)) == p,
{
    tile_limits(h);
    let x = h.gx();
    let y = h.gy();
    let r = p.row;
    let c = p.col;
    let s = p.split;
    radix(r, y, h.height);
    flatten(s, r / h.height, h.splits, y);
    flatten(s * y + r / h.height, c / 32, h.splits * y, x);
    let cta = (s * y + r / h.height) * x + c / 32;
    lemma_div_denominator(cta, x, y);
    let local = r % h.height * 32 + c % 32;
    flatten(r % h.height, c % 32, h.height, 32);
    flatten(cta, local, h.splits * y * x, h.threads());
    column(h.thread(p), h);
}

pub proof fn encode(h: Tile, t: int)
    requires
        h.valid(),
        0 <= t < h.count(),
    ensures
        h.contains(h.point(t)),
        h.height == 1 ==> h.point(t).row < h.m,
        h.thread(h.point(t)) == t,
{
    tile_limits(h);
    let x = h.gx();
    let y = h.gy();
    let cta = t / h.threads();
    assert(h.splits * y > 0) by (nonlinear_arith)
        requires
            h.splits > 0,
            y > 0,
    ;
    radix(t, h.splits * y * x, h.threads());
    radix(cta, h.splits * y, x);
    radix(cta / x, h.splits, y);
    lemma_div_denominator(cta, x, y);
    let local = t % h.threads();
    radix(local, h.height, 32);
    flatten(cta / x % y, local / 32, y, h.height);
    flatten(cta % x, t % 32, x, 32);
    column(t, h);
}

pub proof fn cell_owner(h: Tile, q: Shape)
    requires
        h.valid(),
        inside(h.output(), q),
    ensures
        0 <= h.owner(q) < h.count(),
        h.pos(h.point(h.owner(q))) == q,
        h.point(h.owner(q)).row < h.m,
{
    tile_limits(h);
    let p = h.from_pos(q);
    if h.splits == 2 {
        assert(q =~= seq![q[0], q[1], q[2]]);
    } else {
        assert(q =~= seq![q[0], q[1]]);
    }
    assert(h.pos(p) =~= q);
    decode(h, p);
}

pub proof fn owner_cell(h: Tile, t: int)
    requires
        h.valid(),
        0 <= t < h.count(),
        h.point(t).row < h.m,
    ensures
        inside(h.output(), h.pos(h.point(t))),
        h.owner(h.pos(h.point(t))) == t,
{
    encode(h, t);
    let p = h.point(t);
    let q = h.pos(p);
    assert(h.from_pos(q) == p);
    assert forall|i: int| 0 <= i < h.output().len() implies 0 <= #[trigger] q[i]
        < h.output()[i] by {
        if h.splits == 2 {
            assert(i == 0 || i == 1 || i == 2);
        } else {
            assert(i == 0 || i == 1);
        }
    }
}

} // verus!
