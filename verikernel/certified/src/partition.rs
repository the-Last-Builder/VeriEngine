//! A compact inverse certificate for a family of affine row maps.
//! The certificate only grows with the number of unrolled stores per thread.
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{
    lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse, lemma_mod_bound,
};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// Row `first + step * t` for flattened thread `t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowMap {
    pub first: u32,
    pub step: u32,
}

pub open spec fn row_at(maps: Seq<RowMap>, i: int, t: int) -> int {
    maps[i].first as int + maps[i].step as int * t
}

pub open spec fn writer(
    t_count: int,
    maps: Seq<RowMap>,
    inverse: Seq<usize>,
    contiguous: bool,
    row: int,
) -> (int, int) {
    if contiguous {
        (inverse[row % (maps.len() as int)] as int, row / (maps.len() as int))
    } else {
        (inverse[row / t_count] as int, row % t_count)
    }
}

/// Both compositions are identities. The first rules out holes, the second
/// rules out overlapping writes and out-of-range writers, including extras.
pub open spec fn exact_partition(
    rows: int,
    t_count: int,
    maps: Seq<RowMap>,
    inverse: Seq<usize>,
    contiguous: bool,
) -> bool {
    &&& (forall|r: int|
        0 <= r < rows ==> {
            let w = #[trigger] writer(t_count, maps, inverse, contiguous, r);
            &&& 0 <= w.0 < maps.len()
            &&& 0 <= w.1 < t_count
            &&& row_at(maps, w.0, w.1) == r
        })
    &&& (forall|i: int, t: int|
        0 <= i < maps.len() && 0 <= t < t_count ==> {
            let r = #[trigger] row_at(maps, i, t);
            &&& 0 <= r < rows
            &&& writer(t_count, maps, inverse, contiguous, r) == (i, t)
        })
}

proof fn unpack(r: int, hi: int, lo: int)
    requires
        hi > 0,
        lo > 0,
        0 <= r < hi * lo,
    ensures
        0 <= r / lo < hi,
        0 <= r % lo < lo,
        r == lo * (r / lo) + r % lo,
{
    lemma_fundamental_div_mod(r, lo);
    lemma_mod_bound(r, lo);
    assert(0 <= r / lo < hi) by (nonlinear_arith)
        requires
            lo > 0,
            0 <= r < hi * lo,
            0 <= r % lo < lo,
            r == lo * (r / lo) + r % lo,
    ;
}

proof fn pack(q: int, r: int, hi: int, lo: int)
    requires
        0 <= q < hi,
        0 <= r < lo,
    ensures
        0 <= lo * q + r < hi * lo,
        (lo * q + r) / lo == q,
        (lo * q + r) % lo == r,
{
    lemma_mul_inequality(0, q, lo);
    lemma_mul_inequality(q + 1, hi, lo);
    lemma_mul_is_distributive_add_other_way(lo, q, 1);
    lemma_mul_basics(lo);
    lemma_mul_is_commutative(lo, q);
    lemma_fundamental_div_mod_converse(lo * q + r, lo, q, r);
}

proof fn prove_partition(
    rows: int,
    n: int,
    maps: Seq<RowMap>,
    inv: Seq<usize>,
    contiguous: bool,
    a: int,
    b: int,
)
    requires
        n > 0,
        0 < maps.len() == inv.len(),
        rows == n * maps.len(),
        a == (if contiguous {
            maps.len() as int
        } else {
            1int
        }),
        b == (if contiguous {
            1int
        } else {
            n
        }),
        forall|k: int|
            0 <= k < inv.len() ==> {
                let i = #[trigger] inv[k] as int;
                &&& 0 <= i < maps.len()
                &&& maps[i].first == b * k
            },
        forall|i: int|
            0 <= i < maps.len() ==> {
                let m = #[trigger] maps[i];
                &&& m.step == a
                &&& 0 <= m.first as int / b < inv.len()
                &&& inv[m.first as int / b] == i
                &&& m.first as int % b == 0
            },
    ensures
        exact_partition(rows, n, maps, inv, contiguous),
{
    let s = maps.len() as int;
    assert(n * s == s * n) by (nonlinear_arith);
    assert forall|r: int| 0 <= r < rows implies {
        let w = #[trigger] writer(n, maps, inv, contiguous, r);
        &&& 0 <= w.0 < maps.len()
        &&& 0 <= w.1 < n
        &&& row_at(maps, w.0, w.1) == r
    } by {
        if contiguous {
            unpack(r, n, s);
            assert(inv[r % s] < s);
        } else {
            unpack(r, s, n);
            assert(inv[r / n] < s);
        }
    }
    assert forall|i: int, t: int| 0 <= i < maps.len() && 0 <= t < n implies {
        let r = #[trigger] row_at(maps, i, t);
        &&& 0 <= r < rows
        &&& writer(n, maps, inv, contiguous, r) == (i, t)
    } by {
        let k = maps[i].first as int / b;
        assert(inv[k] == i);
        assert(maps[i].first == b * k);
        if contiguous {
            pack(t, k, n, s);
        } else {
            pack(k, t, s, n);
        }
    }
}

fn wide_product(x: u32, y: u32) -> (z: u64)
    ensures
        z == x as int * y as int,
{
    assert(0 <= x as int * y as int <= u64::MAX) by (nonlinear_arith)
        requires
            0 <= x <= u32::MAX,
            0 <= y <= u32::MAX,
    ;
    (x as u64) * (y as u64)
}

/// Check a proposed inverse permutation of the store sites. Each thread owns
/// either consecutive rows or one row in each of several disjoint intervals.
pub fn check_row_partition(
    rows: u32,
    threads: u32,
    maps: &Vec<RowMap>,
    inverse: &Vec<usize>,
    contiguous: bool,
) -> (ok: bool)
    ensures
        ok ==> exact_partition(rows as int, threads as int, maps@, inverse@, contiguous),
{
    if threads == 0 || maps.is_empty() || maps.len() != inverse.len() || maps.len()
        > u32::MAX as usize || wide_product(threads, maps.len() as u32) != rows as u64 {
        return false;
    }
    let a = if contiguous {
        maps.len() as u32
    } else {
        1u32
    };
    let b = if contiguous {
        1u32
    } else {
        threads
    };
    let mut k = 0usize;
    while k < maps.len()
        invariant
            0 <= k <= maps.len() == inverse.len() <= u32::MAX,
            b > 0,
            forall|j: int|
                0 <= j < k ==> {
                    let i = #[trigger] inverse@[j] as int;
                    &&& 0 <= i < maps.len()
                    &&& maps@[i].first == b as int * j
                },
            forall|i: int|
                0 <= i < k ==> {
                    let m = #[trigger] maps@[i];
                    &&& m.step == a
                    &&& 0 <= m.first as int / (b as int) < inverse.len()
                    &&& inverse@[m.first as int / (b as int)] == i
                    &&& m.first as int % (b as int) == 0
                },
        decreases maps.len() - k,
    {
        let i = inverse[k];
        if i >= maps.len() || maps[i].first as u64 != wide_product(b, k as u32) {
            return false;
        }
        let m = maps[k];
        let j = (m.first / b) as usize;
        if m.step != a || j >= inverse.len() || inverse[j] != k || m.first % b != 0 {
            return false;
        }
        k = k + 1;
    }
    proof {
        prove_partition(
            rows as int,
            threads as int,
            maps@,
            inverse@,
            contiguous,
            a as int,
            b as int,
        );
    }
    true
}

} // verus!
