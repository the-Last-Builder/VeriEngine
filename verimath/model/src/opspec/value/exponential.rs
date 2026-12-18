//! Finite exponential polynomials. The bounds compare truncations, without
//! requiring a limit or a logarithm to exist.
use super::*;

verus! {

pub open spec fn term(x: real, n: nat) -> real {
    pow(x, n) / factorial(n)
}

/// Includes the term of degree `n`.
pub open spec fn poly(x: real, n: nat) -> real {
    partial(|k: nat| term(x, k), n + 1)
}

proof fn term_step(x: real, n: nat)
    requires
        n > 0,
    ensures
        n as real * term(x, n) == x * term(x, (n - 1) as nat),
{
    let p = (n - 1) as nat;
    series_denominators_positive(p);
    let a = pow(x, p);
    let b = factorial(p);
    let k = n as real;
    assert(k * (x * a / (k * b)) == x * (a / b)) by (nonlinear_arith)
        requires
            k > 0real,
            b > 0real,
    ;
}

pub(crate) proof fn poly_step(x: real, n: nat)
    ensures
        term(x, 0) == 1real,
        poly(x, 0) == 1real,
        n > 0 ==> n as real * term(x, n) == x * term(x, (n - 1) as nat),
        n > 0 ==> poly(x, n) == poly(x, (n - 1) as nat) + term(x, n),
{
    assert(partial(|k: nat| term(x, k), 0) == 0real);
    if n > 0 {
        term_step(x, n);
    }
}

proof fn term_monotone(x: real, y: real, n: nat)
    requires
        0real <= x <= y,
    ensures
        0real <= term(x, n) <= term(y, n),
    decreases n,
{
    if n > 0 {
        let p = (n - 1) as nat;
        term_monotone(x, y, p);
        term_step(x, n);
        term_step(y, n);
        assert(0real <= term(x, n) <= term(y, n)) by (nonlinear_arith)
            requires
                0real <= x <= y,
                0real <= term(x, p) <= term(y, p),
                n as real > 0real,
                n as real * term(x, n) == x * term(x, p),
                n as real * term(y, n) == y * term(y, p),
        ;
    }
}

pub proof fn poly_monotone(x: real, y: real, n: nat, m: nat)
    requires
        0real <= x <= y,
        n <= m,
    ensures
        1real <= poly(x, n) <= poly(y, m),
    decreases m,
{
    let p = (m - 1) as nat;
    poly_step(y, m);
    if n < m {
        poly_monotone(x, y, n, p);
        term_monotone(y, y, m);
    } else {
        poly_step(x, n);
        if m > 0 {
            poly_monotone(x, y, p, p);
            term_monotone(x, y, m);
        }
    }
}

/// Starting at degree `n + 1`, each subsequent term is at most half
/// its predecessor. The bound is uniform in the finite endpoint `m`.
pub proof fn poly_tail(x: real, n: nat, m: nat)
    requires
        x >= 0real,
        2real * x <= (n + 2) as real,
        n <= m,
    ensures
        poly(x, m) <= poly(x, n) + 2real * term(x, n + 1),
    decreases m - n,
{
    term_monotone(x, x, n + 1);
    if n < m {
        poly_tail(x, n + 1, m);
        poly_step(x, n + 1);
        term_step(x, n + 2);
        assert(2real * term(x, n + 2) <= term(x, n + 1)) by (nonlinear_arith)
            requires
                (n + 2) as real > 0real,
                2real * x <= (n + 2) as real,
                term(x, n + 1) >= 0real,
                (n + 2) as real * term(x, n + 2) == x * term(x, n + 1),
        ;
    }
}

// Prefix of the diagonal i + j = d, indexed by i in [0, len).
spec fn diagonal(x: real, y: real, d: nat, len: nat) -> real {
    partial(|i: nat| term(x, i) * term(y, (d - i) as nat), len)
}

// Split d into i + j. Multiplication by i shifts a term from the
// preceding diagonal with factor x, and multiplication by j with factor y.
// In a prefix ending at i, only the final j-weight remains unpaired.
proof fn diagonal_step(x: real, y: real, d: nat, i: nat)
    requires
        0 < d,
        i <= d,
    ensures
        d as real * diagonal(x, y, d, i + 1) == (x + y) * diagonal(x, y, (d - 1) as nat, i) + (d
            - i) as real * (term(x, i) * term(y, (d - i) as nat)),
    decreases i,
{
    let e = (d - 1) as nat;
    if i == 0 {
        assert(diagonal(x, y, d, 0) == 0real);
        assert(diagonal(x, y, e, 0) == 0real);
        assert(diagonal(x, y, d, 1) == term(x, 0) * term(y, d));
        assert((x + y) * diagonal(x, y, e, 0) == 0real) by (nonlinear_arith)
            requires
                diagonal(x, y, e, 0) == 0real,
        ;
    } else {
        let h = (i - 1) as nat;
        let j = (d - i) as nat;
        diagonal_step(x, y, d, h);
        term_step(x, i);
        term_step(y, j + 1);
        let a = term(x, h);
        let b = term(y, j);
        let c = term(x, i);
        let f = term(y, j + 1);
        let u = diagonal(x, y, d, i);
        let v = diagonal(x, y, e, h);
        assert(diagonal(x, y, d, i + 1) == u + c * b);
        assert(diagonal(x, y, e, i) == v + a * b);
        let k = i as real;
        let l = j as real;
        let t = (j + 1) as real;
        assert((k + l) * (u + c * b) == (k + l) * u + (k * c) * b + l * (c * b))
            by (nonlinear_arith);
        assert(t * (a * f) == a * (t * f)) by (nonlinear_arith);
        assert((x + y) * (v + a * b) == (x + y) * v + (x * a) * b + a * (y * b))
            by (nonlinear_arith);
        assert(d as real == k + l);
        assert(k * c == x * a);
        assert(t * f == y * b);
        assert(d as real * u == (x + y) * v + t * (a * f));
        assert(d as real * (u + c * b) == (x + y) * (v + a * b) + l * (c * b));
    }
}

proof fn convolution(x: real, y: real, d: nat)
    ensures
        diagonal(x, y, d, d + 1) == term(x + y, d),
    decreases d,
{
    if d == 0 {
        assert(diagonal(x, y, 0, 0) == 0real);
        assert(diagonal(x, y, 0, 1) == term(x, 0) * term(y, 0));
        assert(term(x, 0) == 1real);
        assert(term(y, 0) == 1real);
        assert(term(x + y, 0) == 1real);
    } else {
        let e = (d - 1) as nat;
        convolution(x, y, e);
        diagonal_step(x, y, d, d);
        term_step(x + y, d);
        let a = diagonal(x, y, d, d + 1);
        let b = term(x + y, d);
        assert((d - d) as real * (term(x, d) * term(y, 0)) == 0real) by (nonlinear_arith);
        assert(d as real * a == (x + y) * diagonal(x, y, e, d));
        assert(diagonal(x, y, e, d) == term(x + y, e));
        assert(a == b) by (nonlinear_arith)
            requires
                d as real > 0real,
                d as real * a == d as real * b,
        ;
    }
}

// Sum by rows over i + j <= d, restricted to i < len.
spec fn triangle(x: real, y: real, d: nat, len: nat) -> real {
    partial(|i: nat| term(x, i) * poly(y, (d - i) as nat), len)
}

// Increasing the degree adds one diagonal, including a new row at i = d.
proof fn add_diagonal(x: real, y: real, d: nat, len: nat)
    requires
        0 < d,
        len <= d,
    ensures
        triangle(x, y, d, len) == triangle(x, y, (d - 1) as nat, len) + diagonal(x, y, d, len),
    decreases len,
{
    if len > 0 {
        let i = (len - 1) as nat;
        let j = (d - i) as nat;
        add_diagonal(x, y, d, i);
        poly_step(y, j);
        assert(term(x, i) * poly(y, j) == term(x, i) * poly(y, (j - 1) as nat) + term(x, i) * term(
            y,
            j,
        )) by (nonlinear_arith)
            requires
                poly(y, j) == poly(y, (j - 1) as nat) + term(y, j),
        ;
    }
}

proof fn sum_triangle(x: real, y: real, d: nat)
    ensures
        triangle(x, y, d, d + 1) == poly(x + y, d),
    decreases d,
{
    convolution(x, y, d);
    poly_step(y, 0);
    if d == 0 {
        poly_step(x + y, 0);
        assert(triangle(x, y, d, 0) == 0real);
    } else {
        let e = (d - 1) as nat;
        sum_triangle(x, y, e);
        add_diagonal(x, y, d, d);
        poly_step(x + y, d);
    }
}

// The square [0,n]^2 lies between the degree-n and degree-2n triangles.
// Compare the first r + 1 rows of all three domains.
proof fn compare_rows(x: real, y: real, n: nat, r: nat)
    requires
        0real <= x,
        0real <= y,
        r <= n,
    ensures
        triangle(x, y, n, r + 1) <= poly(x, r) * poly(y, n) <= triangle(x, y, 2 * n, r + 1),
    decreases r,
{
    term_monotone(x, x, r);
    poly_monotone(y, y, (n - r) as nat, n);
    poly_monotone(y, y, n, (2 * n - r) as nat);
    let a = term(x, r);
    let b = poly(y, (n - r) as nat);
    let c = poly(y, n);
    let f = poly(y, (2 * n - r) as nat);
    assert(a * b <= a * c <= a * f) by (nonlinear_arith)
        requires
            a >= 0real,
            b <= c <= f,
    ;
    if r == 0 {
        poly_step(x, 0);
        assert(triangle(x, y, n, 0) == 0real);
        assert(triangle(x, y, 2 * n, 0) == 0real);
    } else {
        let p = (r - 1) as nat;
        compare_rows(x, y, n, p);
        poly_step(x, r);
        assert(poly(x, r) * c == poly(x, p) * c + a * c) by (nonlinear_arith)
            requires
                poly(x, r) == poly(x, p) + a,
        ;
    }
}

proof fn remaining_rows(x: real, y: real, n: nat, r: nat)
    requires
        0real <= x,
        0real <= y,
        n <= r <= 2 * n,
    ensures
        triangle(x, y, 2 * n, n + 1) <= triangle(x, y, 2 * n, r + 1),
    decreases r,
{
    if n < r {
        remaining_rows(x, y, n, (r - 1) as nat);
        let j = (2 * n - r) as nat;
        term_monotone(x, x, r);
        poly_monotone(y, y, j, j);
        assert(term(x, r) * poly(y, j) >= 0real) by (nonlinear_arith)
            requires
                term(x, r) >= 0real,
                poly(y, j) >= 0real,
        ;
    }
}

pub proof fn poly_product(x: real, y: real, n: nat)
    requires
        0real <= x,
        0real <= y,
    ensures
        poly(x + y, n) <= poly(x, n) * poly(y, n) <= poly(x + y, 2 * n),
{
    sum_triangle(x, y, n);
    sum_triangle(x, y, 2 * n);
    compare_rows(x, y, n, n);
    remaining_rows(x, y, n, 2 * n);
}

// At zero the tail vanishes, even when the retained degree is zero.
proof fn zero_input(m: nat)
    ensures
        poly(0real, m) == 1real,
{
    poly_step(0real, 1);
    poly_monotone(0real, 0real, 0, m);
    poly_tail(0real, 0, m);
}

proof fn signed_term(a: real, i: nat)
    requires
        a >= 0real,
    ensures
        -term(a, i) <= term(-a, i) <= term(a, i),
    decreases i,
{
    if i > 0 {
        let j = (i - 1) as nat;
        signed_term(a, j);
        term_step(a, i);
        term_step(-a, i);
        assert(-term(a, i) <= term(-a, i) <= term(a, i)) by (nonlinear_arith)
            requires
                a >= 0real,
                i as real > 0real,
                -term(a, j) <= term(-a, j) <= term(a, j),
                i as real * term(a, i) == a * term(a, j),
                i as real * term(-a, i) == -a * term(-a, j),
        ;
    }
}

// The first `len` rows of the square outside its inner triangle.
spec fn excess(x: real, y: real, n: nat, len: nat) -> real {
    partial(|i: nat| term(x, i), len) * poly(y, n) - triangle(x, y, n, len)
}

proof fn excess_step(x: real, y: real, n: nat, i: nat)
    requires
        i <= n,
    ensures
        excess(x, y, n, i + 1) == excess(x, y, n, i) + term(x, i) * (poly(y, n) - poly(
            y,
            (n - i) as nat,
        )),
{
    let s = partial(|k: nat| term(x, k), i);
    let t = term(x, i);
    let p = poly(y, n);
    let q = poly(y, (n - i) as nat);
    assert((s + t) * p - t * q == s * p + t * (p - q)) by (nonlinear_arith);
}

proof fn signed_excess(a: real, n: nat, len: nat)
    requires
        a >= 0real,
        len <= n + 1,
    ensures
        -excess(a, a, n, len) <= excess(-a, a, n, len) <= excess(a, a, n, len),
    decreases len,
{
    if len > 0 {
        let i = (len - 1) as nat;
        signed_excess(a, n, i);
        excess_step(a, a, n, i);
        excess_step(-a, a, n, i);
        signed_term(a, i);
        poly_monotone(a, a, (n - i) as nat, n);
        let d = poly(a, n) - poly(a, (n - i) as nat);
        assert(-(term(a, i) * d) <= term(-a, i) * d <= term(a, i) * d) by (nonlinear_arith)
            requires
                d >= 0real,
                -term(a, i) <= term(-a, i) <= term(a, i),
        ;
    }
}

/// Opposite arguments cancel on every complete diagonal of positive degree.
/// Bound the remaining signed rows by those at positive arguments.
pub(crate) proof fn poly_inverse_error(a: real, n: nat)
    requires
        a >= 0real,
    ensures
        abs(poly(-a, n) * poly(a, n) - 1real) <= poly(2real * a, 2 * n) - poly(2real * a, n),
{
    sum_triangle(-a, a, n);
    zero_input(n);
    sum_triangle(a, a, n);
    signed_excess(a, n, n + 1);
    poly_product(a, a, n);
}

/// Strict comparisons at the two reciprocal rounding boundaries. All
/// arithmetic is rational; the lower argument includes the finite tail bound.
pub proof fn log_two_bounds()
    ensures
        poly(16777216real / 24204407real, 9) + 2real * term(16777216real / 24204407real, 10)
            < 2real,
        2real < poly(16777216real / 24204405real, 9),
{
    // At fixed rational arguments these recurrences are linear equalities.
    // No factorial or power needs to be expanded through the entire sum.
    let x = 16777216real / 24204407real;
    poly_step(x, 1);
    poly_step(x, 2);
    poly_step(x, 3);
    poly_step(x, 4);
    poly_step(x, 5);
    poly_step(x, 6);
    poly_step(x, 7);
    poly_step(x, 8);
    poly_step(x, 9);
    term_step(x, 10);
    let y = 16777216real / 24204405real;
    poly_step(y, 1);
    poly_step(y, 2);
    poly_step(y, 3);
    poly_step(y, 4);
    poly_step(y, 5);
    poly_step(y, 6);
    poly_step(y, 7);
    poly_step(y, 8);
    poly_step(y, 9);
}

} // verus!
