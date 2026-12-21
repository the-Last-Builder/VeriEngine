//! Index and value projections shared by the mathematical reduction and
//! the two physical traversals of the same row.
use super::*;

verus! {

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Row {
    pub h: Grid,
    pub c: Config,
    pub i: int,
}

impl Row {
    pub open spec fn valid(self) -> bool {
        &&& self.h.bound() && tensors(&self.h.s, self.c)
        &&& 0 <= self.i < (self.h.inp.dims)(0) <= 32768
    }

    pub open spec fn width(self) -> int {
        self.c.width as int
    }

    pub open spec fn thread(self, l: int) -> int {
        self.i * 32 + l
    }

    pub open spec fn coords(self, j: int) -> Shape {
        seq![self.i, j]
    }

    pub open spec fn data(self, b: u32, j: int) -> Location {
        entry(b, self.i, j)
    }

    pub open spec fn output(self, j: int) -> Location {
        self.h.pos(self.coords(j))
    }

    pub open spec fn weight(self, j: int) -> Location {
        Location { b: 1, p: seq![j] }
    }

    pub open spec fn gain(self, j: int) -> real {
        Storage::Bf16.decode(self.h.old(self.weight(j)))
    }

    pub open spec fn real(self, b: u32, j: int) -> real {
        Storage::Bf16.decode(self.h.old(self.data(b, j)))
    }

    pub open spec fn input(self, j: int) -> Number {
        let a = exact(self.real(0, j));
        if self.c.add {
            a.plus(exact(self.real(2, j)))
        } else {
            a
        }
    }

    pub open spec fn square(self, j: int) -> Number {
        self.input(j).times(self.input(j))
    }

    #[verifier::opaque]
    pub open spec fn sum(self, n: nat) -> Number
        decreases n,
    {
        if n == 0 {
            exact(0real)
        } else {
            self.sum((n - 1) as nat).plus(self.square(n - 1))
        }
    }

    pub open spec fn total(self) -> Number {
        self.sum(self.c.width as nat)
    }

    pub open spec fn mean(self) -> real {
        self.total().x * self.c.scale() + 1real / 65536real
    }
}

pub proof fn addressable(r: Row, j: int)
    requires
        r.valid(),
        0 <= j < r.width(),
    ensures
        ({
            let h = r.h;
            let k = r.i * r.width() + j;
            &&& h.out() == r.c.out() && h.dtype() == Storage::Bf16
            &&& 0 <= k <= u32::MAX
            &&& h.output(r.coords(j)) && flat(h, r.output(j)) == k
            &&& h.valid(r.weight(j)) && flat(h, r.weight(j)) == j
            &&& h.valid(r.data(0, j)) && flat(h, r.data(0, j)) == k
            &&& r.c.add ==> h.valid(r.data(2, j)) && flat(h, r.data(2, j)) == k
            &&& access_at(&h.s, 0) == Some(Access::In)
            &&& access_at(&h.s, 1) == Some(Access::In)
            &&& r.c.add ==> access_at(&h.s, 2) == Some(Access::In)
        }),
{
    let h = r.h;
    let w = r.c.width as u64;
    rows(h, 0, 0, w);
    cell(h, 0, r.i, j);
    vector(h, 1, w);
    singleton(h, 1, j);
    if r.c.add {
        rows(h, 2, 0, w);
        cell(h, 2, r.i, j);
    }
    rows(h, h.out(), 0, w);
    cell(h, h.out(), r.i, j);
    assert(!null_slot_protected_at(&h.s, h.out() as int));
    if r.c.width == 128 {
        assert(r.i * r.width() == r.i * 128);
    } else {
        assert(r.i * r.width() == r.i * 4096);
    }
}

pub proof fn range(r: Row, j: int)
    requires
        r.valid(),
        0 <= j < r.width(),
    ensures
        -1real <= r.real(0, j) <= 1real,
        r.c.add ==> -1real <= r.real(2, j) <= 1real,
        -1real <= r.gain(j) <= 1real,
        r.input(j).valid,
        -2real <= r.input(j).x <= 2real,
        abs(r.input(j).x) <= r.input(j).mag <= 2real,
        r.square(j).valid,
        0real <= r.square(j).x <= r.square(j).mag <= 4real,
{
    hide(Storage::decode);
    addressable(r, j);
    domain::read(r.h, r.data(0, j), -1, 1);
    domain::read(r.h, r.weight(j), -1, 1);
    if r.c.add {
        domain::read(r.h, r.data(2, j), -1, 1);
    }
    let a = r.input(j);
    let x = a.x;
    let m = a.mag;
    assert(-m <= x <= m <= 2real);
    assert(0real <= x * x <= m * m <= 4real) by (nonlinear_arith)
        requires
            -m <= x <= m <= 2real,
    ;
}

pub proof fn prefix(r: Row, n: nat)
    requires
        r.valid(),
        n <= r.c.width,
    ensures
        r.sum(n).valid,
        0real <= r.sum(n).x <= r.sum(n).mag <= 4real * n as real,
        n > 0 ==> r.sum(n) == r.sum((n - 1) as nat).plus(r.square(n - 1)),
        n == 0 ==> r.sum(n) == exact(0real),
    decreases n,
{
    hide(Row::square);
    reveal(Row::sum);
    if n > 0 {
        prefix(r, (n - 1) as nat);
        range(r, n - 1);
    }
}

pub proof fn total(r: Row)
    requires
        r.valid(),
    ensures
        r.total().valid,
        0real <= r.total().x <= r.total().mag <= 4real * r.width() as real,
        1real / 65536real <= r.mean() <= 5real,
{
    prefix(r, r.c.width as nat);
    if r.c.width == 128 {
    } else {
        assert(r.c.width == 4096);
    }
}

} // verus!
