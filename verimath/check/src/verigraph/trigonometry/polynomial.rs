//! A polynomial and its derivative have a uniform quadratic remainder
//! on every bounded interval. Prove the four construction rules directly.
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

#[allow(dead_code)]
pub(super) ghost struct Polynomial {
    pub f: spec_fn(real) -> real,
    pub d: spec_fn(real) -> real,
}

pub(super) proof fn times(a: real, b: real, m: real, n: real)
    requires
        abs(a) <= m,
        abs(b) <= n,
    ensures
        abs(a * b) <= m * n,
{
    assert(-(m * n) <= a * b <= m * n) by (nonlinear_arith)
        requires
            -m <= a <= m,
            -n <= b <= n,
    ;
}

pub(super) proof fn magnitude(a: real, b: real)
    ensures
        abs(a * b) == abs(a) * abs(b),
{
    times(a, b, abs(a), abs(b));
    assert(abs(a) * abs(b) <= abs(a * b)) by (nonlinear_arith)
        requires
            abs(a) == a || abs(a) == -a,
            abs(b) == b || abs(b) == -b,
            -abs(a * b) <= a * b <= abs(a * b),
    ;
}

impl Polynomial {
    pub(super) open spec fn estimate(self, x: real, y: real, m: real) -> bool {
        let h = y - x;
        &&& abs((self.f)(x)) <= m
        &&& abs((self.d)(x)) <= m
        &&& abs((self.f)(y) - (self.f)(x) - h * (self.d)(x)) <= m * h * h
    }

    pub(super) open spec fn bound(self, b: real, m: real) -> bool {
        &&& m >= 1real
        &&& forall|x: real, y: real|
            abs(x) <= b && abs(y) <= b && abs(y - x) <= 1real ==> #[trigger] self.estimate(x, y, m)
    }

    pub(super) open spec fn regular(self, b: real) -> bool {
        exists|m: real| #[trigger] self.bound(b, m)
    }

    pub(super) open spec fn constant(x: real) -> Polynomial {
        Polynomial { f: |t: real| x, d: |t: real| 0real }
    }

    pub(super) open spec fn identity() -> Polynomial {
        Polynomial { f: |t: real| t, d: |t: real| 1real }
    }

    pub(super) open spec fn add(self, q: Polynomial) -> Polynomial {
        Polynomial { f: |t: real| (self.f)(t) + (q.f)(t), d: |t: real| (self.d)(t) + (q.d)(t) }
    }

    pub(super) open spec fn mul(self, q: Polynomial) -> Polynomial {
        Polynomial {
            f: |t: real| (self.f)(t) * (q.f)(t),
            d: |t: real| (self.d)(t) * (q.f)(t) + (self.f)(t) * (q.d)(t),
        }
    }

    pub(super) proof fn basic(a: real, b: real)
        requires
            b >= 1real,
        ensures
            Self::constant(a).regular(b),
            Self::identity().regular(b),
    {
        let m = abs(a) + 1real;
        assert forall|x: real, y: real|
            abs(x) <= b && abs(y) <= b && abs(y - x) <= 1real implies #[trigger] Self::constant(
            a,
        ).estimate(x, y, m) by {
            assert(m * (y - x) * (y - x) >= 0real && b * (y - x) * (y - x) >= 0real)
                by (nonlinear_arith)
                requires
                    m >= 1real,
                    b >= 1real,
            ;
        }
        assert forall|x: real, y: real|
            abs(x) <= b && abs(y) <= b && abs(y - x)
                <= 1real implies #[trigger] Self::identity().estimate(x, y, b) by {
            assert(b * (y - x) * (y - x) >= 0real) by (nonlinear_arith)
                requires
                    b >= 1real,
            ;
        }
        assert(Self::constant(a).bound(b, m));
        assert(Self::identity().bound(b, b));
    }

    pub(super) proof fn sum(self, q: Polynomial, b: real)
        requires
            self.regular(b),
            q.regular(b),
        ensures
            self.add(q).regular(b),
    {
        let m = choose|m: real| #[trigger] self.bound(b, m);
        let n = choose|n: real| #[trigger] q.bound(b, n);
        assert forall|x: real, y: real|
            abs(x) <= b && abs(y) <= b && abs(y - x) <= 1real implies #[trigger] self.add(
            q,
        ).estimate(x, y, m + n) by {
            assert(self.estimate(x, y, m));
            assert(q.estimate(x, y, n));
            let h = y - x;
            assert(h * ((self.d)(x) + (q.d)(x)) == h * (self.d)(x) + h * (q.d)(x) && (m + n) * h * h
                == m * h * h + n * h * h) by (nonlinear_arith);
        }
        assert(self.add(q).bound(b, m + n));
    }

    pub(super) proof fn product(self, q: Polynomial, b: real)
        requires
            self.regular(b),
            q.regular(b),
        ensures
            self.mul(q).regular(b),
    {
        let m = choose|m: real| #[trigger] self.bound(b, m);
        let n = choose|n: real| #[trigger] q.bound(b, n);
        assert(4real * m * n >= 1real) by (nonlinear_arith)
            requires
                m >= 1real,
                n >= 1real,
        ;
        assert forall|x: real, y: real|
            abs(x) <= b && abs(y) <= b && abs(y - x) <= 1real implies #[trigger] self.mul(
            q,
        ).estimate(x, y, 4real * m * n) by {
            assert(self.estimate(x, y, m));
            assert(q.estimate(x, y, n));
            assert(q.estimate(y, y, n));
            self.product_estimate(q, x, y, m, n);
        }
        assert(self.mul(q).bound(b, 4real * m * n));
    }

    proof fn product_estimate(self, q: Polynomial, x: real, y: real, m: real, n: real)
        requires
            abs(y - x) <= 1real,
            self.estimate(x, y, m),
            q.estimate(x, y, n),
            q.estimate(y, y, n),
        ensures
            self.mul(q).estimate(x, y, 4real * m * n),
    {
        let h = y - x;
        let a = (self.f)(x);
        let b = (q.f)(x);
        let c = (self.d)(x);
        let d = (q.d)(x);
        let u = (self.f)(y);
        let v = (q.f)(y);
        times(a, b, m, n);
        times(a, d, m, n);
        times(c, b, m, n);
        times(u - a - h * c, v, m * h * h, n);
        times(a, v - b - h * d, m, n * h * h);
        times(h, d, abs(h), n);
        times(h, c, abs(h), m);
        assert(n * h * h <= abs(h) * n) by (nonlinear_arith)
            requires
                abs(h) <= 1real,
                -abs(h) <= h <= abs(h),
                n >= 0real,
        ;
        times(h * c, v - b, abs(h) * m, 2real * (abs(h) * n));
        assert((u - a - h * c) * v == u * v - a * v - h * c * v) by (nonlinear_arith);
        assert(a * (v - b - h * d) == a * v - a * b - h * (a * d)) by (nonlinear_arith);
        assert(h * c * (v - b) == h * c * v - h * (c * b)) by (nonlinear_arith);
        assert(h * (c * b + a * d) == h * (c * b) + h * (a * d)) by (nonlinear_arith);
        assert(u * v - a * b - h * (c * b + a * d) == (u - a - h * c) * v + a * (v - b - h * d) + h
            * c * (v - b));
        assert(abs(h) * abs(h) == h * h) by (nonlinear_arith)
            requires
                abs(h) == h || abs(h) == -h,
        ;
        assert(abs(h) * m * (2real * (abs(h) * n)) == 2real * m * n * (abs(h) * abs(h)))
            by (nonlinear_arith);
        assert(4real * m * n * h * h == m * h * h * n + m * (n * h * h) + 2real * m * n * (h * h)
            && 4real * m * n == 4real * (m * n)) by (nonlinear_arith);
    }

    pub(super) proof fn same(self, q: Polynomial, b: real)
        requires
            self.regular(b),
            forall|x: real| #[trigger] (self.f)(x) == (q.f)(x),
            forall|x: real| #[trigger] (self.d)(x) == (q.d)(x),
        ensures
            q.regular(b),
    {
        assert(self.f =~= q.f);
        assert(self.d =~= q.d);
    }
}

} // verus!
