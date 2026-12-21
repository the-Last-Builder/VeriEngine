//! Algebra of an AllReduce over any binary addition tree. Rank order and
//! association are unrestricted. Each internal node contributes one rounding
//! error, bounded by the stated collective contract.
use super::partial::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub ghost enum Tree {
    Rank(int),
    Add { left: Box<Tree>, right: Box<Tree>, error: real },
}

pub open spec fn multiplicity(t: &Tree, i: int) -> int
    decreases t,
{
    match t {
        Tree::Rank(j) => if *j == i {
            1
        } else {
            0
        },
        Tree::Add { left, right, .. } => multiplicity(left, i) + multiplicity(right, i),
    }
}

pub open spec fn valid(t: &Tree, n: int, budget: real) -> bool
    decreases t,
{
    match t {
        Tree::Rank(j) => 0 <= *j < n,
        Tree::Add { left, right, error } => {
            &&& abs(*error) <= budget
            &&& valid(left, n, budget)
            &&& valid(right, n, budget)
        },
    }
}

pub open spec fn all_ranks(t: &Tree, n: int, budget: real) -> bool {
    &&& valid(t, n, budget)
    &&& forall|i: int| 0 <= i < n ==> #[trigger] multiplicity(t, i) == 1
}

pub open spec fn combine(t: &Tree, f: Line) -> real
    decreases t,
{
    match t {
        Tree::Rank(j) => f(*j),
        Tree::Add { left, right, error } => combine(left, f) + combine(right, f) + *error,
    }
}

spec fn ideal(t: &Tree, f: Line) -> real
    decreases t,
{
    match t {
        Tree::Rank(j) => f(*j),
        Tree::Add { left, right, .. } => ideal(left, f) + ideal(right, f),
    }
}

spec fn weighted(t: &Tree, f: Line, n: int) -> real
    decreases
            if n > 0 {
                n
            } else {
                0int
            },
{
    if n <= 0 {
        0real
    } else {
        weighted(t, f, n - 1) + multiplicity(t, n - 1) as real * f(n - 1)
    }
}

proof fn leaf(t: &Tree, f: Line, n: int)
    requires
        t is Rank,
        0 <= t->Rank_0,
        n >= 0,
    ensures
        weighted(t, f, n) == if t->Rank_0 < n {
            f(t->Rank_0)
        } else {
            0real
        },
    decreases n,
{
    if n > 0 {
        leaf(t, f, n - 1);
        if t->Rank_0 == n - 1 {
            assert(multiplicity(t, n - 1) == 1);
            assert(multiplicity(t, n - 1) as real * f(n - 1) == f(n - 1)) by (nonlinear_arith)
                requires
                    multiplicity(t, n - 1) == 1,
            ;
            assert(weighted(t, f, n - 1) == 0real);
        } else {
            assert(multiplicity(t, n - 1) == 0);
            assert(multiplicity(t, n - 1) as real * f(n - 1) == 0real) by (nonlinear_arith)
                requires
                    multiplicity(t, n - 1) == 0,
            ;
        }
    }
}

proof fn linear(t: &Tree, f: Line, n: int)
    requires
        t is Add,
        n >= 0,
    ensures
        weighted(t, f, n) == weighted(&t->Add_left, f, n) + weighted(&t->Add_right, f, n),
    decreases n,
{
    if n > 0 {
        linear(t, f, n - 1);
        let a = multiplicity(&t->Add_left, n - 1);
        let b = multiplicity(&t->Add_right, n - 1);
        let x = f(n - 1);
        assert((a + b) as real * x == a as real * x + b as real * x) by (nonlinear_arith);
    }
}

proof fn regroup(t: &Tree, f: Line, n: int, budget: real)
    requires
        valid(t, n, budget),
        n > 0,
    ensures
        ideal(t, f) == weighted(t, f, n),
    decreases t,
{
    match t {
        Tree::Rank(_) => leaf(t, f, n),
        Tree::Add { left, right, .. } => {
            regroup(left, f, n, budget);
            regroup(right, f, n, budget);
            linear(t, f, n);
        },
    }
}

pub open spec fn prefix(f: Line, n: int) -> real
    decreases
            if n > 0 {
                n
            } else {
                0int
            },
{
    if n <= 0 {
        0real
    } else {
        prefix(f, n - 1) + f(n - 1)
    }
}

spec fn unit() -> Line {
    |_: int| 1real
}

proof fn once(t: &Tree, f: Line, n: int)
    requires
        n >= 0,
        forall|i: int| 0 <= i < n ==> #[trigger] multiplicity(t, i) == 1,
    ensures
        weighted(t, f, n) == prefix(f, n),
        weighted(t, unit(), n) == n as real,
    decreases n,
{
    if n > 0 {
        once(t, f, n - 1);
        assert(multiplicity(t, n - 1) == 1);
    }
}

proof fn roundoff(t: &Tree, f: Line, n: int, budget: real)
    requires
        valid(t, n, budget),
    ensures
        abs(combine(t, f) - ideal(t, f)) <= (ideal(t, unit()) - 1real) * budget,
    decreases t,
{
    if let Tree::Add { left, right, error } = t {
        roundoff(left, f, n, budget);
        roundoff(right, f, n, budget);
        let a = ideal(left, unit());
        let b = ideal(right, unit());
        assert(ideal(t, unit()) == a + b);
        assert(abs(combine(t, f) - ideal(t, f)) <= abs(combine(left, f) - ideal(left, f)) + abs(
            combine(right, f) - ideal(right, f),
        ) + abs(*error));
        assert((a + b - 1real) * budget == (a - 1real) * budget + (b - 1real) * budget + budget)
            by (nonlinear_arith);
    } else {
        assert(ideal(t, unit()) == 1real);
        assert(combine(t, f) == ideal(t, f));
    }
}

/// Reordering an exact sum has zero cost. A full binary tree with n
/// leaves adds at most (n-1) times the per-addition absolute error.
pub proof fn all_reduce(t: &Tree, f: Line, n: int, budget: real)
    requires
        n > 0,
        all_ranks(t, n, budget),
    ensures
        abs(combine(t, f) - prefix(f, n)) <= (n - 1) as real * budget,
{
    regroup(t, f, n, budget);
    regroup(t, unit(), n, budget);
    once(t, f, n);
    roundoff(t, f, n, budget);
}

} // verus!
