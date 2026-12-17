//! Exact rational reductions, interval coverage and loop induction.
#[cfg(verus_only)]
use crate::ir_aux::LoopKind;
#[cfg(verus_only)]
use crate::lifting::{lemma_loop_bound_terminates, loop_cond_holds, loop_iv_at};
use crate::numerics::*;
use verikernel_spec_model::CmpOp;
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_is_commutative, lemma_mul_is_distributive_add, lemma_mul_strict_inequality,
};
use vstd::prelude::*;

verus! {

/// Exact rational matrix contraction `sum_{k=0..k_len} A[m, k] * B[n, k]` (or `B[k, n]`).
pub open spec fn spec_contract_term(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    k: int,
) -> SpecRat {
    rat_mul(
        lhs(m, k),
        if transpose_rhs {
            rhs(n, k)
        } else {
            rhs(k, n)
        },
    )
}

pub open spec fn spec_ideal_contract_sum(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    k_len: nat,
) -> SpecRat
    decreases k_len,
{
    if k_len == 0 {
        rat_zero()
    } else {
        let prev = (k_len - 1) as nat;
        rat_add(
            spec_ideal_contract_sum(lhs, rhs, transpose_rhs, m, n, prev),
            spec_contract_term(lhs, rhs, transpose_rhs, m, n, prev as int),
        )
    }
}

/// Exact rational cancellation-free magnitude `sum_{k=0..k_len} |A[m, k] * B[n, k]|`.
pub open spec fn spec_ideal_contract_mag(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    k_len: nat,
) -> SpecRat
    decreases k_len,
{
    if k_len == 0 {
        rat_zero()
    } else {
        let prev = (k_len - 1) as nat;
        rat_add(
            spec_ideal_contract_mag(lhs, rhs, transpose_rhs, m, n, prev),
            rat_abs(spec_contract_term(lhs, rhs, transpose_rhs, m, n, prev as int)),
        )
    }
}

/// Exact rational weighted sum `sum_{j=0..count} weights(j) * vals(j)`.
pub open spec fn spec_ideal_weighted_sum(
    weights: spec_fn(int) -> SpecRat,
    vals: spec_fn(int) -> SpecRat,
    count: nat,
) -> SpecRat
    decreases count,
{
    if count == 0 {
        rat_zero()
    } else {
        let prev = (count - 1) as nat;
        rat_add(
            spec_ideal_weighted_sum(weights, vals, prev),
            rat_mul(weights(prev as int), vals(prev as int)),
        )
    }
}

/// Exact rational denominator `sum_{j=0..count} weights(j)`.
pub open spec fn spec_weight_sum(weights: spec_fn(int) -> SpecRat, count: nat) -> SpecRat
    decreases count,
{
    if count == 0 {
        rat_zero()
    } else {
        let prev = (count - 1) as nat;
        rat_add(spec_weight_sum(weights, prev), weights(prev as int))
    }
}

/// Reduction on the half-open interval `[start, start + count)`.
pub open spec fn spec_contract_range(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    transpose_rhs: bool,
    m: int,
    n: int,
    start: nat,
    count: nat,
) -> SpecRat
    decreases count,
{
    if count == 0 {
        rat_zero()
    } else {
        rat_add(
            spec_contract_range(lhs, rhs, transpose_rhs, m, n, start, (count - 1) as nat),
            spec_contract_term(lhs, rhs, transpose_rhs, m, n, start + count - 1),
        )
    }
}

pub proof fn lemma_ideal_contract_sum_wf(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    t: bool,
    m: int,
    n: int,
    count: nat,
)
    requires
        forall|k: int|
            0 <= k < count ==> rat_wf(#[trigger] spec_contract_term(lhs, rhs, t, m, n, k)),
    ensures
        rat_wf(spec_ideal_contract_sum(lhs, rhs, t, m, n, count)),
    decreases count,
{
    broadcast use group_rat_wf;

    if count > 0 {
        lemma_ideal_contract_sum_wf(lhs, rhs, t, m, n, (count - 1) as nat);
    }
}

/// Joining consecutive tiles preserves the exact contraction, including empty tiles.
pub proof fn lemma_ideal_contract_sum_split(
    lhs: spec_fn(int, int) -> SpecRat,
    rhs: spec_fn(int, int) -> SpecRat,
    t: bool,
    m: int,
    n: int,
    split: nat,
    tail: nat,
)
    requires
        forall|k: int|
            0 <= k < split + tail ==> rat_wf(#[trigger] spec_contract_term(lhs, rhs, t, m, n, k)),
    ensures
        rat_wf(spec_contract_range(lhs, rhs, t, m, n, split, tail)),
        rat_eq(
            spec_ideal_contract_sum(lhs, rhs, t, m, n, split + tail),
            rat_add(
                spec_ideal_contract_sum(lhs, rhs, t, m, n, split),
                spec_contract_range(lhs, rhs, t, m, n, split, tail),
            ),
        ),
    decreases tail,
{
    broadcast use group_rat_wf;

    let a = spec_ideal_contract_sum(lhs, rhs, t, m, n, split);
    lemma_ideal_contract_sum_wf(lhs, rhs, t, m, n, split);
    if tail == 0 {
        lemma_rat_add_zero(a);
        lemma_rat_eq_sym(rat_add(a, rat_zero()), a);
    } else {
        let prev = (tail - 1) as nat;
        let b = spec_contract_range(lhs, rhs, t, m, n, split, prev);
        let c = spec_contract_term(lhs, rhs, t, m, n, split + tail - 1);
        let ab = spec_ideal_contract_sum(lhs, rhs, t, m, n, split + prev);
        lemma_ideal_contract_sum_split(lhs, rhs, t, m, n, split, prev);
        lemma_ideal_contract_sum_wf(lhs, rhs, t, m, n, split + prev);
        lemma_rat_add_congr(ab, rat_add(a, b), c, c);
        lemma_rat_add_assoc(a, b, c);
        lemma_rat_eq_trans(rat_add(ab, c), rat_add(rat_add(a, b), c), rat_add(a, rat_add(b, c)));
    }
}

proof fn lemma_weight_sum_nonnegative(w: spec_fn(int) -> SpecRat, count: nat)
    requires
        forall|j: int| 0 <= j < count ==> rat_wf(#[trigger] w(j)) && rat_le(rat_zero(), w(j)),
    ensures
        rat_wf(spec_weight_sum(w, count)),
        rat_le(rat_zero(), spec_weight_sum(w, count)),
    decreases count,
{
    broadcast use group_rat_wf;

    if count > 0 {
        let prev = (count - 1) as nat;
        lemma_weight_sum_nonnegative(w, prev);
        lemma_rat_add_le_compat(rat_zero(), spec_weight_sum(w, prev), rat_zero(), w(count - 1));
        lemma_rat_add_zero(rat_zero());
        lemma_rat_le_trans(rat_zero(), rat_add(rat_zero(), rat_zero()), spec_weight_sum(w, count));
    }
}

pub proof fn lemma_causal_attn_denominator_nonzero(w: spec_fn(int) -> SpecRat, query_row: nat)
    requires
        forall|j: int| 0 <= j <= query_row ==> rat_wf(#[trigger] w(j)) && rat_le(rat_zero(), w(j)),
        rat_lt(rat_zero(), w(query_row as int)),
    ensures
        rat_wf(spec_weight_sum(w, query_row + 1)),
        rat_lt(rat_zero(), spec_weight_sum(w, query_row + 1)),
        !rat_eq(spec_weight_sum(w, query_row + 1), rat_zero()),
{
    broadcast use group_rat_wf;

    let x = w(query_row as int);
    let sum = spec_weight_sum(w, query_row + 1);
    lemma_weight_sum_nonnegative(w, query_row);
    lemma_rat_add_le_compat(rat_zero(), spec_weight_sum(w, query_row), x, x);
    lemma_rat_add_zero(x);
    lemma_rat_le_trans(x, rat_add(rat_zero(), x), sum);
    lemma_rat_order_props(rat_zero(), x);
    lemma_rat_order_props(rat_zero(), sum);
    lemma_rat_order_props(sum, rat_zero());
    if rat_le(sum, rat_zero()) {
        lemma_rat_le_trans(x, sum, rat_zero());
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KInterval {
    pub lo: u32,
    pub hi: u32,
}

#[derive(PartialEq, Eq, Debug)]
pub struct DisjointIntervals {
    pub spans: Vec<KInterval>,
}

pub open spec fn spec_intervals_wf(s: Seq<KInterval>) -> bool {
    forall|i: int|
        0 <= i < s.len() ==> (#[trigger] s[i].lo < s[i].hi && (i > 0 ==> s[i - 1].hi <= s[i].lo))
}

pub open spec fn spec_intervals_contain(s: Seq<KInterval>, k: int) -> bool {
    exists|i: int| 0 <= i < s.len() && #[trigger] s[i].lo <= k < s[i].hi
}

pub open spec fn spec_intervals_exact_range(s: Seq<KInterval>, lo: int, hi: int) -> bool {
    spec_intervals_wf(s) && lo < hi && forall|k: int| spec_intervals_contain(s, k) <==> lo <= k < hi
}

/// Append in increasing order, coalescing a touching endpoint but never an overlap.
fn append_span(out: &mut Vec<KInterval>, x: KInterval) -> (ok: bool)
    requires
        spec_intervals_wf(old(out)@),
    ensures
        ok ==> spec_intervals_wf(final(out)@),
        ok ==> forall|k: int|
            spec_intervals_contain(final(out)@, k) <==> spec_intervals_contain(old(out)@, k) || x.lo
                <= k < x.hi,
{
    if x.lo >= x.hi {
        return false;
    }
    let n = out.len();
    if n > 0 && out[n - 1].hi > x.lo {
        return false;
    }
    if n > 0 && out[n - 1].hi == x.lo {
        let lo = out[n - 1].lo;
        out.set(n - 1, KInterval { lo, hi: x.hi });
    } else {
        out.push(x);
    }
    proof {
        let before = old(out)@;
        let after = out@;
        let last = after.len() - 1;
        assert forall|i: int| 0 <= i < after.len() implies (#[trigger] after[i].lo < after[i].hi
            && (i > 0 ==> after[i - 1].hi <= after[i].lo)) by {
            if i < last {
                assert(before[i] == after[i]);
            }
        }
        assert forall|k: int|
            spec_intervals_contain(after, k) <==> spec_intervals_contain(before, k) || x.lo <= k
                < x.hi by {
            if spec_intervals_contain(after, k) {
                let j = choose|j: int|
                    0 <= j < after.len() && #[trigger] after[j].lo <= k < after[j].hi;
                if j < n && k < x.lo {
                    assert(before[j].lo <= k < before[j].hi);
                }
            }
            if spec_intervals_contain(before, k) {
                let j = choose|j: int| 0 <= j < n && #[trigger] before[j].lo <= k < before[j].hi;
                assert(after[j].lo <= k < after[j].hi);
            }
            if x.lo <= k < x.hi {
                assert(after[last].lo <= k < after[last].hi);
            }
        }
    }
    true
}

/// Failure leaves the input untouched, including when given an invalid public span list.
pub fn insert_disjoint_interval(cov: &mut DisjointIntervals, lo: u32, hi: u32) -> (ok: bool)
    ensures
        !ok ==> final(cov).spans@ == old(cov).spans@,
        ok ==> lo < hi && spec_intervals_wf(final(cov).spans@),
        ok ==> forall|k: int|
            spec_intervals_contain(final(cov).spans@, k) <==> spec_intervals_contain(
                old(cov).spans@,
                k,
            ) || lo <= k < hi,
        ok ==> forall|i: int|
            0 <= i < old(cov).spans@.len() ==> #[trigger] old(cov).spans@[i].hi <= lo || hi <= old(
                cov,
            ).spans@[i].lo,
{
    if lo >= hi {
        return false;
    }
    let mut out = Vec::new();
    let mut inserted = false;
    let mut i = 0usize;
    let ghost s = cov.spans@;
    while i < cov.spans.len() || !inserted
        invariant
            cov.spans@ == s,
            s == old(cov).spans@,
            i <= s.len(),
            spec_intervals_wf(out@),
            forall|j: int| 0 <= j < i ==> #[trigger] s[j].hi <= lo || hi <= s[j].lo,
            forall|k: int| #[trigger]
                spec_intervals_contain(out@, k) <==> spec_intervals_contain(s.take(i as int), k)
                    || (inserted && lo <= k < hi),
        decreases
                s.len() - i,
                if inserted {
                    0int
                } else {
                    1int
                },
    {
        if !inserted && (i == cov.spans.len() || lo <= cov.spans[i].lo) {
            if !append_span(&mut out, KInterval { lo, hi }) {
                return false;
            }
            inserted = true;
        } else {
            let x = cov.spans[i];
            if (x.hi > lo && hi > x.lo) || !append_span(&mut out, x) {
                return false;
            }
            proof {
                let a = s.take(i as int);
                let b = s.take(i + 1);
                assert forall|k: int|
                    spec_intervals_contain(b, k) <==> spec_intervals_contain(a, k) || x.lo <= k
                        < x.hi by {
                    assert(b[i as int] == x);
                    if spec_intervals_contain(b, k) {
                        let j = choose|j: int|
                            0 <= j < b.len() && #[trigger] b[j].lo <= k < b[j].hi;
                        if j < i {
                            assert(a[j] == b[j]);
                        }
                    }
                    if spec_intervals_contain(a, k) {
                        let j = choose|j: int|
                            0 <= j < a.len() && #[trigger] a[j].lo <= k < a[j].hi;
                        assert(b[j] == a[j]);
                    }
                }
            }
            i += 1;
        }
    }
    assert(s.take(i as int) =~= s);
    cov.spans = out;
    true
}

pub fn covers_exact_range(cov: &DisjointIntervals, lo: u32, hi: u32) -> (ok: bool)
    ensures
        ok ==> spec_intervals_exact_range(cov.spans@, lo as int, hi as int),
{
    if lo >= hi {
        return false;
    }
    let mut end = lo;
    let mut i = 0usize;
    let ghost s = cov.spans@;
    while i < cov.spans.len()
        invariant
            s == cov.spans@,
            i <= s.len(),
            lo <= end,
            i > 0 ==> s[i - 1].hi == end,
            forall|j: int|
                0 <= j < i ==> (lo <= #[trigger] s[j].lo < s[j].hi <= end && (j > 0 ==> s[j - 1].hi
                    == s[j].lo)),
            forall|k: int| lo <= k < end ==> #[trigger] spec_intervals_contain(s, k),
        decreases s.len() - i,
    {
        let x = cov.spans[i];
        if end != x.lo || x.lo >= x.hi {
            return false;
        }
        assert forall|k: int| end <= k < x.hi implies #[trigger] spec_intervals_contain(s, k) by {
            assert(s[i as int].lo <= k < s[i as int].hi);
        }
        end = x.hi;
        i += 1;
    }
    end == hi
}

/// The union after each iteration adds exactly the next translated half-open interval.
pub open spec fn prefix_contains(s: Seq<KInterval>, step: int, trips: nat, k: int) -> bool
    decreases trips,
{
    trips > 0 && (prefix_contains(s, step, (trips - 1) as nat, k) || spec_intervals_contain(
        s,
        k - loop_iv_at(0, step, (trips - 1) as nat),
    ))
}

proof fn lemma_prefix(s: Seq<KInterval>, step: int, trips: nat, k: int)
    requires
        spec_intervals_exact_range(s, 0, step),
    ensures
        prefix_contains(s, step, trips, k) <==> 0 <= k < loop_iv_at(0, step, trips),
    decreases trips,
{
    if trips > 0 {
        let t = (trips - 1) as nat;
        lemma_prefix(s, step, t, k);
        lemma_mul_is_distributive_add(step, t as int, 1);
        assert(loop_iv_at(0, step, trips) == loop_iv_at(0, step, t) + step);
        assert(loop_iv_at(0, step, t) >= 0) by (nonlinear_arith)
            requires
                step > 0,
                t >= 0,
        ;
        assert(spec_intervals_contain(s, k - loop_iv_at(0, step, t)) <==> 0 <= k - loop_iv_at(
            0,
            step,
            t,
        ) < step);
    }
}

/// Shared producer/consumer loop induction, for every admissible value of the K parameter.
pub proof fn lemma_k_loop_coverage(s: Seq<KInterval>, step: int, iters: nat, k: int)
    requires
        spec_intervals_exact_range(s, 0, step),
        step * iters <= u32::MAX,
    ensures
        prefix_contains(s, step, iters, k) <==> 0 <= k < step * iters,
        !loop_cond_holds(1, CmpOp::Lt, step * iters, loop_iv_at(0, step, iters)),
        forall|t: nat| t < iters ==> 0 <= #[trigger] loop_iv_at(0, step, t) < step * iters,
{
    let limit = step * iters;
    assert forall|t: nat| t < iters implies 0 <= #[trigger] loop_iv_at(0, step, t) < limit by {
        lemma_mul_strict_inequality(t as int, iters as int, step);
        lemma_mul_is_commutative(step, t as int);
        lemma_mul_is_commutative(step, iters as int);
        assert(step * t >= 0) by (nonlinear_arith)
            requires
                step > 0,
                t >= 0,
        ;
    }
    assert forall|t: nat| 0 <= #[trigger] loop_iv_at(0, step, t) < limit implies loop_iv_at(
        0,
        step,
        t,
    ) + step <= limit by {
        if iters < t {
            lemma_mul_strict_inequality(iters as int, t as int, step);
            lemma_mul_is_commutative(step, t as int);
            lemma_mul_is_commutative(step, iters as int);
        }
        lemma_mul_is_distributive_add(step, t as int, 1);
        if t + 1 < iters {
            assert(loop_iv_at(0, step, t + 1) < limit);
        }
    }
    let exit = lemma_loop_bound_terminates(
        LoopKind::While,
        1,
        CmpOp::Lt,
        limit,
        0,
        step,
        0,
        u32::MAX as int,
    );
    if exit > iters {
        assert(loop_cond_holds(1, CmpOp::Lt, limit, loop_iv_at(0, step, iters)));
    }
    assert(exit == iters);
    lemma_prefix(s, step, iters, k);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn insert_disjoint_interval_merges_both_neighbors_and_rejects_overlap() {
        let mut cov = DisjointIntervals { spans: vec![] };
        for lo in [48, 16, 0] {
            assert!(insert_disjoint_interval(&mut cov, lo, lo + 16));
        }
        assert!(!covers_exact_range(&cov, 0, 64));
        for (lo, hi) in [(16, 32), (31, 33), (32, 49), (64, 64), (16, 0)] {
            assert!(!insert_disjoint_interval(&mut cov, lo, hi));
        }
        assert!(insert_disjoint_interval(&mut cov, 32, 48));
        assert_eq!(cov.spans, [KInterval { lo: 0, hi: 64 }]);
        assert!(covers_exact_range(&cov, 0, 64));
        assert!(!covers_exact_range(&cov, 0, 48));
        let mut malformed = DisjointIntervals {
            spans: vec![KInterval { lo: 0, hi: 20 }, KInterval { lo: 16, hi: 32 }],
        };
        assert!(!insert_disjoint_interval(&mut malformed, 32, 48));
        assert!(!covers_exact_range(&malformed, 0, 32));
    }
}
