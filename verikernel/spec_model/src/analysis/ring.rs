//! Extend the nonnegative product to all cuts. Only the nonnegative
//! distributive law needs new lower witnesses; signs use additive inverses.
use super::addition::*;
use super::multiplication::*;
use super::positive::*;
use super::*;

verus! {

impl Cut {
    #[verifier::opaque]
    pub open spec fn mul(self, y: Cut) -> Cut {
        if self.nonnegative() {
            if y.nonnegative() {
                self.product(y)
            } else {
                self.product(y.neg()).neg()
            }
        } else if y.nonnegative() {
            self.neg().product(y).neg()
        } else {
            self.neg().product(y.neg())
        }
    }
}

proof fn signs(x: Cut)
    requires
        x.wf(),
    ensures
        x.neg().wf(),
        x.neg().neg() == x,
        x.nonnegative() || x.neg().nonnegative(),
        x.nonnegative() && x.neg().nonnegative() ==> x == Cut::point(0real),
{
    let zero = Cut::point(0real);
    lemma_point(0real);
    lemma_neg(x);
    lemma_add_zero(x.neg());
    lemma_add(zero, x.neg());
    lemma_sub_order(zero, x);
    lemma_order(zero, x);
}

pub proof fn lemma_mul(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.mul(y).wf(),
        x.mul(y) == y.mul(x),
        x.nonnegative() && y.nonnegative() ==> x.mul(y) == x.product(y),
        x.nonnegative() && y.nonnegative() ==> x.mul(y).nonnegative(),
{
    reveal(Cut::mul);
    signs(x);
    signs(y);
    let a = if x.nonnegative() {
        x
    } else {
        x.neg()
    };
    let b = if y.nonnegative() {
        y
    } else {
        y.neg()
    };
    lemma_product(a, b);
    if x.nonnegative() != y.nonnegative() {
        lemma_neg(a.product(b));
    }
}

pub proof fn lemma_mul_zero(x: Cut)
    requires
        x.wf(),
    ensures
        x.mul(Cut::point(0real)) == Cut::point(0real),
        Cut::point(0real).mul(x) == Cut::point(0real),
{
    let zero = Cut::point(0real);
    lemma_point(0real);
    lemma_add_points(0real, 0real);
    signs(x);
    lemma_mul(x, zero);
    let a = if x.nonnegative() {
        x
    } else {
        x.neg()
    };
    lemma_product(a, zero);
    assert(a.product(zero).le(zero));
    lemma_order(a.product(zero), zero);
    reveal(Cut::mul);
}

proof fn negate_factor(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.neg().mul(y) == x.mul(y).neg(),
{
    signs(x);
    signs(y);
    if x == Cut::point(0real) {
        lemma_mul_zero(y);
        lemma_add_points(0real, 0real);
    } else {
        let a = if x.nonnegative() {
            x
        } else {
            x.neg()
        };
        let b = if y.nonnegative() {
            y
        } else {
            y.neg()
        };
        lemma_product(a, b);
        lemma_neg(a.product(b));
        reveal(Cut::mul);
    }
}

pub proof fn lemma_mul_neg(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.neg().mul(y) == x.mul(y).neg(),
        x.mul(y.neg()) == x.mul(y).neg(),
        x.neg().mul(y.neg()) == x.mul(y),
{
    lemma_mul(x, y);
    lemma_neg(y);
    lemma_mul(x, y.neg());
    negate_factor(x, y);
    negate_factor(y, x);
    negate_factor(x, y.neg());
    lemma_neg(x.mul(y));
}

pub proof fn lemma_mul_one(x: Cut)
    requires
        x.wf(),
    ensures
        x.mul(Cut::point(1real)) == x,
        Cut::point(1real).mul(x) == x,
{
    let one = Cut::point(1real);
    lemma_point(1real);
    lemma_mul(x, one);
    if x.nonnegative() {
        lemma_product_one(x);
    } else {
        signs(x);
        lemma_product_one(x.neg());
        reveal(Cut::mul);
    }
}

pub proof fn lemma_mul_points(a: real, b: real)
    ensures
        Cut::point(a).mul(Cut::point(b)) == Cut::point(a * b),
{
    let x = Cut::point(a);
    let y = Cut::point(b);
    lemma_point(a);
    lemma_point(b);
    lemma_add_points(a, 0real);
    lemma_add_points(b, 0real);
    assert(x.nonnegative() == (a >= 0real)) by {
        if a < 0real {
            assert(!x.above(a));
        }
    }
    assert(y.nonnegative() == (b >= 0real)) by {
        if b < 0real {
            assert(!y.above(b));
        }
    }
    reveal(Cut::mul);
    let u = if a >= 0real {
        a
    } else {
        -a
    };
    let v = if b >= 0real {
        b
    } else {
        -b
    };
    lemma_product_points(u, v);
    lemma_add_points(u * v, 0real);
    assert(a * b == if (a >= 0real) == (b >= 0real) {
        u * v
    } else {
        -(u * v)
    }) by (nonlinear_arith)
        requires
            u == if a >= 0real {
                a
            } else {
                -a
            },
            v == if b >= 0real {
                b
            } else {
                -b
            },
    ;
}

// A negative sample b is harmless even when the second factor is zero.
proof fn sample(x: Cut, y: Cut, a: real, b: real, q: real)
    requires
        a > 0real,
        x.above(a),
        y.above(b),
        q < a * b,
    ensures
        x.product(y).above(q),
{
    if b > 0real {
        lemma_product_intro(x, y, a, b, q);
    } else {
        assert(q < 0real) by (nonlinear_arith)
            requires
                a > 0real,
                b <= 0real,
                q < a * b,
        ;
        lemma_product_nonnegative(x, y);
    }
}

proof fn sum_bounds(y: Cut, z: Cut)
    requires
        y.wf(),
        z.wf(),
        y.nonnegative(),
        z.nonnegative(),
    ensures
        y.add(z).wf(),
        y.add(z).nonnegative(),
        y.le(y.add(z)),
        z.le(y.add(z)),
{
    let zero = Cut::point(0real);
    lemma_point(0real);
    lemma_add(y, z);
    lemma_add_zero(y);
    lemma_add_zero(z);
    lemma_add(zero, y);
    lemma_add(zero, z);
    lemma_add_order(zero, y, z);
    lemma_add_order(zero, z, y);
}

proof fn product_sum(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.nonnegative(),
        y.nonnegative(),
        z.nonnegative(),
    ensures
        x.mul(y.add(z)) == x.mul(y).add(x.mul(z)),
{
    let s = y.add(z);
    let p = x.product(y);
    let r = x.product(z);
    sum_bounds(y, z);
    lemma_mul(x, y);
    lemma_mul(x, z);
    lemma_mul(x, s);
    sum_bounds(p, r);
    assert forall|q: real| #[trigger] x.product(s).above(q) == #[trigger] p.add(r).above(q) by {
        if q >= 0real {
            if x.product(s).above(q) {
                let (a, t) = lemma_product_elim(x, s, q);
                let (b, c) = lemma_add_elim(y, z, t);
                assert(q < a * b + a * c) by (nonlinear_arith)
                    requires
                        a > 0real,
                        q < a * t,
                        t < b + c,
                ;
                let d = (a * b + a * c - q) / 3real;
                sample(x, y, a, b, a * b - d);
                sample(x, z, a, c, a * c - d);
                lemma_add_intro(p, r, a * b - d, a * c - d, q);
            } else if p.add(r).above(q) {
                let (u, v) = lemma_add_elim(p, r, q);
                if u < 0real || v < 0real {
                    // Discard the negative summand; the other suffices.
                    let w = if u < 0real {
                        z
                    } else {
                        y
                    };
                    lemma_product(w, x);
                    lemma_product(s, x);
                    lemma_product_order(w, s, x);
                    assert(x.product(w).above(q));
                } else {
                    let (a1, b) = lemma_product_elim(x, y, u);
                    let (a2, c) = lemma_product_elim(x, z, v);
                    // Use a single lower witness for the shared factor.
                    let a = if a1 < a2 {
                        a2
                    } else {
                        a1
                    };
                    let t = (q / a + b + c) / 2real;
                    assert(0real < t < b + c && q < a * t) by (nonlinear_arith)
                        requires
                            0real <= q < u + v,
                            u < a1 * b,
                            v < a2 * c,
                            0real < a1 <= a,
                            0real < a2 <= a,
                            b > 0real,
                            c > 0real,
                            t == (q / a + b + c) / 2real,
                    ;
                    lemma_add_intro(y, z, b, c, t);
                    lemma_product_intro(x, s, a, t, q);
                }
            }
        }
    }
    lemma_ext(x.product(s), p.add(r));
}

proof fn neg_sum(y: Cut, z: Cut)
    requires
        y.wf(),
        z.wf(),
    ensures
        y.neg().add(z.neg()) == y.add(z).neg(),
{
    lemma_neg(y);
    lemma_neg(z);
    lemma_add(y, z);
    lemma_neg(y.add(z));
    lemma_sub(y, z.neg());
    lemma_add_assoc(y.add(z).neg(), y.add(z), z.neg());
    lemma_add(y.add(z), y.add(z).neg());
    lemma_add_zero(z.neg());
    lemma_add(Cut::point(0real), z.neg());
    assert(y.add(z).neg().add(y) == z.neg());
    lemma_sub(y.add(z).neg(), y.neg());
    lemma_add(z.neg(), y.neg());
}

// When y + z and z are nonnegative and y is negative, distribute over
// z = (y + z) + (-y), then cancel the extra term.
proof fn cancel_summand(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.nonnegative(),
        y.neg().nonnegative(),
        y.add(z).nonnegative(),
    ensures
        x.mul(y.add(z)) == x.mul(y).add(x.mul(z)),
{
    let s = y.add(z);
    lemma_add(y, z);
    lemma_neg(y);
    lemma_sub(z, y.neg());
    product_sum(x, s, y.neg());
    lemma_mul_neg(x, y);
    lemma_mul(x, s);
    lemma_mul(x, y);
    lemma_mul(x, z);
    lemma_sub(x.mul(s), x.mul(y));
    lemma_add(x.mul(y), x.mul(z));
}

proof fn nonnegative_sum(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.nonnegative(),
        y.add(z).nonnegative(),
    ensures
        x.mul(y.add(z)) == x.mul(y).add(x.mul(z)),
{
    if !y.nonnegative() {
        signs(y);
        cancel_summand(x, y, z);
    } else if !z.nonnegative() {
        signs(z);
        lemma_add(y, z);
        cancel_summand(x, z, y);
        lemma_mul(x, y);
        lemma_mul(x, z);
        lemma_add(x.mul(y), x.mul(z));
    } else {
        product_sum(x, y, z);
    }
}

pub proof fn lemma_distributive(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
    ensures
        x.mul(y.add(z)) == x.mul(y).add(x.mul(z)),
    decreases
            if x.nonnegative() {
                0nat
            } else {
                1nat
            },
{
    let s = y.add(z);
    lemma_add(y, z);
    if x.nonnegative() && s.nonnegative() {
        nonnegative_sum(x, y, z);
    } else {
        lemma_mul(x, y);
        lemma_mul(x, z);
        lemma_mul(x, s);
        lemma_mul_neg(x, y);
        lemma_mul_neg(x, z);
        lemma_mul_neg(x, s);
        neg_sum(x.mul(y), x.mul(z));
        if !x.nonnegative() {
            signs(x);
            lemma_distributive(x.neg(), y, z);
        } else {
            signs(s);
            lemma_neg(y);
            lemma_neg(z);
            neg_sum(y, z);
            nonnegative_sum(x, y.neg(), z.neg());
        }
        lemma_neg(x.mul(s));
        lemma_add(x.mul(y), x.mul(z));
        lemma_neg(x.mul(y).add(x.mul(z)));
    }
}

pub proof fn lemma_mul_assoc(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
    ensures
        x.mul(y).mul(z) == x.mul(y.mul(z)),
    decreases
            if x.nonnegative() {
                0nat
            } else {
                1nat
            },
            if y.nonnegative() {
                0nat
            } else {
                1nat
            },
{
    lemma_mul(x, y);
    lemma_mul(y, z);
    if !x.nonnegative() {
        // Move each minus sign one place to the right.
        signs(x);
        lemma_neg(y);
        lemma_mul_neg(x, y);
        lemma_mul_neg(y, z);
        lemma_mul_neg(x, y.mul(z));
        lemma_mul_assoc(x.neg(), y.neg(), z);
    } else if !y.nonnegative() {
        signs(y);
        lemma_neg(z);
        lemma_mul_neg(x, y);
        lemma_mul_neg(y, z);
        lemma_mul_neg(x.mul(y), z);
        lemma_mul_assoc(x, y.neg(), z.neg());
    } else {
        signs(z);
        let w = if z.nonnegative() {
            z
        } else {
            z.neg()
        };
        lemma_mul(y, w);
        lemma_mul(x.mul(y), w);
        lemma_mul(x, y.mul(w));
        lemma_product_assoc(x, y, w);
        if !z.nonnegative() {
            lemma_mul_neg(y, w);
            lemma_mul_neg(x.mul(y), w);
            lemma_mul_neg(x, y.mul(w));
        }
    }
}

pub proof fn lemma_mul_order(x: Cut, y: Cut, z: Cut)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        z.nonnegative(),
    ensures
        x.le(y) ==> x.mul(z).le(y.mul(z)),
        z.above(0real) ==> (x.le(y) == x.mul(z).le(y.mul(z))),
{
    lemma_sub(y, x);
    lemma_sub_order(y, x);
    lemma_neg(x);
    lemma_distributive(z, y, x.neg());
    lemma_mul_neg(z, x);
    lemma_mul(x, z);
    lemma_mul(y, z);
    lemma_mul(y.sub(x), z);
    lemma_sub_order(y.mul(z), x.mul(z));
    if z.above(0real) && x.mul(z).le(y.mul(z)) {
        let d = y.sub(x);
        lemma_reciprocal(z);
        lemma_mul(d.mul(z), z.reciprocal());
        lemma_mul_assoc(d, z, z.reciprocal());
        lemma_mul(z, z.reciprocal());
        lemma_mul_one(d);
    }
}

proof fn signed_endpoint_control()
    ensures
        ({
            let x = Cut::point(-3real);
            let p = x.mul(Cut::point(-2real));
            let q = x.mul(Cut::point(2real));
            &&& p == Cut::point(6real)
            &&& q == Cut::point(-6real)
            &&& p.add(q) == Cut::point(0real)
            &&& !p.add(q).above(0real) && !p.add(q).below(0real)
            &&& x.mul(Cut::point(0real)) == p.add(q)
        }),
{
    lemma_point(-3real);
    lemma_point(-2real);
    lemma_point(2real);
    lemma_mul_points(-3real, -2real);
    lemma_mul_points(-3real, 2real);
    lemma_add_points(-2real, 2real);
    lemma_distributive(Cut::point(-3real), Cut::point(-2real), Cut::point(2real));
    lemma_mul_zero(Cut::point(-3real));
    lemma_point(0real);
}

} // verus!
