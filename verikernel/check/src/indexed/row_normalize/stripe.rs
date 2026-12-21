//! Transpose a rectangular sum. A lane accumulates columns l, l+32, ...
//! and butterfly stages join adjacent power-of-two groups of lanes.
use super::*;

verus! {

impl Row {
    #[verifier::opaque]
    pub open spec fn stripe(self, l: int, n: nat) -> real
        decreases n,
    {
        if n == 0 {
            0real
        } else {
            self.stripe(l, (n - 1) as nat) + self.square(l + 32 * (n - 1)).x
        }
    }

    #[verifier::opaque]
    pub open spec fn group(self, l: int, k: nat, n: nat) -> real
        decreases k,
    {
        if k == 0 {
            0real
        } else {
            self.group(l, (k - 1) as nat, n) + self.stripe(l + k - 1, n)
        }
    }

    pub open spec fn partial(self, l: int, k: nat) -> real {
        self.group(l, k, self.c.trips())
    }
}

pub proof fn lane(r: Row, l: int, n: nat)
    requires
        r.valid(),
        0 <= l < 32,
        n <= r.c.trips(),
    ensures
        0real <= r.stripe(l, n) <= 4real * n as real,
        n == 0 ==> r.stripe(l, n) == 0real,
        n > 0 ==> r.stripe(l, n) == r.stripe(l, (n - 1) as nat) + r.square(l + 32 * (n - 1)).x,
    decreases n,
{
    hide(Row::square);
    reveal(Row::stripe);
    if n > 0 {
        lane(r, l, (n - 1) as nat);
        row::range(r, l + 32 * (n - 1));
    }
}

pub proof fn group(r: Row, l: int, k: nat, n: nat)
    requires
        r.valid(),
        0 <= l,
        l + k <= 32,
        n <= r.c.trips(),
    ensures
        0real <= r.group(l, k, n) <= 512real * k as real,
        k == 0 || n == 0 ==> r.group(l, k, n) == 0real,
        k == 1 ==> r.group(l, k, n) == r.stripe(l, n),
    decreases k,
{
    reveal(Row::group);
    if k > 0 {
        lane(r, l + k - 1, n);
        group(r, l, (k - 1) as nat, n);
        assert(n <= 128);
    }
}

pub proof fn join(r: Row, l: int, k: nat, m: nat)
    requires
        r.valid(),
        0 <= l,
        l + k + m <= 32,
    ensures
        r.partial(l, k + m) == r.partial(l, k) + r.partial(l + k, m),
    decreases m,
{
    reveal(Row::group);
    let n = r.c.trips();
    if m > 0 {
        join(r, l, k, (m - 1) as nat);
    } else {
        assert(r.group(l + k, 0, n) == 0real);
    }
}

proof fn rectangle(r: Row, k: nat, n: nat)
    requires
        r.valid(),
        k <= 32,
        n < r.c.trips(),
    ensures
        r.group(0, k, n + 1) - r.group(0, k, n) == r.sum(n * 32 + k).x - r.sum(n * 32).x,
    decreases k,
{
    hide(Row::square);
    reveal(Row::group);
    if k > 0 {
        rectangle(r, (k - 1) as nat, n);
        lane(r, k - 1, n + 1);
        row::prefix(r, n * 32 + k);
        assert((k - 1) + 32 * n == n * 32 + k - 1);
    }
}

proof fn transpose(r: Row, n: nat)
    requires
        r.valid(),
        n <= r.c.trips(),
    ensures
        r.group(0, 32, n) == r.sum(n * 32).x,
    decreases n,
{
    if n > 0 {
        transpose(r, (n - 1) as nat);
        rectangle(r, 32, (n - 1) as nat);
    } else {
        group(r, 0, 32, 0);
        row::prefix(r, 0);
    }
}

pub proof fn total(r: Row)
    requires
        r.valid(),
    ensures
        r.partial(0, 32) == r.total().x,
{
    assert(r.c.trips() * 32 == r.c.width);
    transpose(r, r.c.trips());
}

} // verus!
