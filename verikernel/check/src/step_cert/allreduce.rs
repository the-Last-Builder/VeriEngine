//! Pointwise FP32 AllReduce. Every interior node rounds the exact sum of
//! its two decoded operands to the nearest representable value, ties to even.
use super::*;
use verimath_check::spec_laws::rounding as laws;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub ghost enum Order {
    Rank(int),
    Add(Box<Order>, Box<Order>),
}

pub type Words = spec_fn(int) -> int;

pub open spec fn count(t: &Order) -> int
    decreases t,
{
    match t {
        Order::Rank(_) => 1,
        Order::Add(l, r) => count(l) + count(r),
    }
}

pub open spec fn uses(t: &Order, i: int) -> int
    decreases t,
{
    match t {
        Order::Rank(j) => if i == *j {
            1
        } else {
            0
        },
        Order::Add(l, r) => uses(l, i) + uses(r, i),
    }
}

pub open spec fn in_group(t: &Order, n: int) -> bool
    decreases t,
{
    match t {
        Order::Rank(j) => 0 <= *j < n,
        Order::Add(l, r) => in_group(l, n) && in_group(r, n),
    }
}

pub open spec fn permutation(t: &Order, n: int) -> bool {
    &&& in_group(t, n)
    &&& count(t) == n
    &&& forall|i: int| 0 <= i < n ==> #[trigger] uses(t, i) == 1
}

pub open spec fn exact_sum(a: int, b: int) -> SpecRat {
    rat_add(binary_value(Storage::F32, a), binary_value(Storage::F32, b))
}

pub open spec fn plus(a: int, b: int) -> int {
    let neg = a >= Storage::F32.sign_bit() && b >= Storage::F32.sign_bit();
    choose|v: int| #[trigger] rn_cell(Storage::F32, v, exact_sum(a, b), neg)
}

pub open spec fn sum(t: &Order, words: Words) -> int
    decreases t,
{
    match t {
        Order::Rank(i) => words(*i),
        Order::Add(l, r) => plus(sum(l, words), sum(r, words)),
    }
}

pub open spec fn value(t: &Order, words: Words) -> real {
    Storage::F32.decode(sum(t, words))
}

pub open spec fn line(words: Words) -> partial::Line {
    |i: int| Storage::F32.decode(words(i))
}

pub open spec fn observed(t: &Order, words: Words) -> tree::Tree
    decreases t,
{
    match t {
        Order::Rank(i) => tree::Tree::Rank(*i),
        Order::Add(l, r) => tree::Tree::Add {
            left: Box::new(observed(l, words)),
            right: Box::new(observed(r, words)),
            error: value(t, words) - (value(l, words) + value(r, words)),
        },
    }
}

proof fn round(a: int, b: int, err: real)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        abs(Storage::F32.decode(a) + Storage::F32.decode(b)) <= two(127),
        abs(Storage::F32.decode(a) + Storage::F32.decode(b)) <= 16777216real * err,
        two(-149) <= err,
    ensures
        Storage::F32.finite(plus(a, b)),
        abs(Storage::F32.decode(plus(a, b)) - (Storage::F32.decode(a) + Storage::F32.decode(b)))
            <= err,
{
    let f = Storage::F32;
    let neg = a >= f.sign_bit() && b >= f.sign_bit();
    let x = exact_sum(a, b);
    laws::lemma_binary_value(f, a);
    laws::lemma_binary_value(f, b);
    laws::lemma_rat_add(binary_value(f, a), binary_value(f, b));
    assert(rat_real(x) == f.decode(a) + f.decode(b));
    lemma_pow2_unfold(128);
    lemma_pow2_strictly_increases(103, 127);
    assert(f.castable(rat_real(x)));
    let c = laws::lemma_rn_cell_exists(x, neg);
    assert(exists|v: int| #[trigger] rn_cell(f, v, x, neg));
    assert(rn_cell(f, plus(a, b), x, neg));
    laws::lemma_cell_error(plus(a, b), x, neg);
}

pub proof fn positive(t: &Order)
    ensures
        count(t) >= 1,
        count(t) == 1 ==> t is Rank,
    decreases t,
{
    if let Order::Add(l, r) = t {
        positive(l);
        positive(r);
    }
}

pub proof fn interpret(t: &Order, words: Words, rank: int)
    ensures
        tree::combine(&observed(t, words), line(words)) == value(t, words),
        tree::multiplicity(&observed(t, words), rank) == uses(t, rank),
    decreases t,
{
    if let Order::Add(l, r) = t {
        interpret(l, words, rank);
        interpret(r, words, rank);
    }
}

pub open spec fn bounded(words: Words, n: int, cap: real) -> bool {
    forall|i: int|
        0 <= i < n ==> Storage::F32.finite(#[trigger] words(i)) && abs(
            Storage::F32.decode(words(i)),
        ) <= cap
}

pub open spec fn safe(n: int, cap: real, err: real) -> bool {
    let peak = n as real * (cap + err);
    &&& cap >= 0real && err >= 0real
    &&& peak <= two(127)
    &&& peak <= 16777216real * err
    &&& err >= two(-149)
}

/// A subtree with k leaves has at most k-1 roundings. The unrounded
/// value at its root is small enough to meet the per-addition constraint.
pub proof fn subtree(t: &Order, words: Words, n: int, cap: real, err: real)
    requires
        in_group(t, n),
        count(t) <= n,
        bounded(words, n, cap),
        safe(n, cap, err),
    ensures
        Storage::F32.finite(sum(t, words)),
        abs(value(t, words)) <= count(t) as real * (cap + err) - err,
        tree::valid(&observed(t, words), n, err),
    decreases t,
{
    match t {
        Order::Rank(i) => {
            assert(Storage::F32.finite(words(*i)));
            assert(count(t) as real * (cap + err) == cap + err);
        },
        Order::Add(l, r) => {
            positive(l);
            positive(r);
            subtree(l, words, n, cap, err);
            subtree(r, words, n, cap, err);
            let m = count(t) as real;
            let x = value(l, words) + value(r, words);
            let a = count(l) as real;
            let b = count(r) as real;
            let w = cap + err;
            assert(m * w == a * w + b * w) by (nonlinear_arith)
                requires
                    m == a + b,
            ;
            assert(abs(x) <= m * w - 2real * err);
            assert(m * w <= n as real * w) by (nonlinear_arith)
                requires
                    0real <= w,
                    m <= n as real,
            ;
            round(sum(l, words), sum(r, words), err);
            assert(abs(value(t, words) - x) <= err);
        },
    }
}

} // verus!
