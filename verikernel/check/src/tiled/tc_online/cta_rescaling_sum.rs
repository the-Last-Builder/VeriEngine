//! A row is partitioned into four stripes of consecutive pairs.
//! The numerical sum and the ideal mass use the same column permutation.
use super::cta_rescaling_add::*;
use super::error_p_hw::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub ghost struct Mass {
    pub exact: real,
    pub ideal: Cut,
    pub hit: bool,
}

impl Mass {
    pub open spec fn zero() -> Mass {
        Mass { exact: 0real, ideal: Cut::point(0real), hit: false }
    }

    pub open spec fn plus(self, b: Mass) -> Mass {
        Mass { exact: self.exact + b.exact, ideal: self.ideal.add(b.ideal), hit: self.hit || b.hit }
    }

    pub open spec fn accum(self, w: int, d: nat, k: nat) -> bool {
        &&& self.ideal.wf()
        &&& mass_rounding(w, self.exact, d, k)
        &&& (self.hit ==> Storage::F32.decode(w) >= 1real)
    }
}

pub open spec fn stripe_col(q: int, k: int) -> int {
    8 * (k / 2) + 2 * q + k % 2
}

pub open spec fn stripe_count(q: int, n: int) -> nat {
    (2 * (n / 8) + if n % 8 <= 2 * q {
        0int
    } else if n % 8 == 2 * q + 1 {
        1int
    } else {
        2int
    }) as nat
}

pub open spec fn stripe_mass(v: Seq<Mass>, q: int, k: nat) -> Mass
    decreases k,
{
    if k == 0 {
        Mass::zero()
    } else {
        stripe_mass(v, q, (k - 1) as nat).plus(v[stripe_col(q, k - 1)])
    }
}

pub open spec fn prefix_mass(v: Seq<Mass>, n: nat) -> Mass
    decreases n,
{
    if n == 0 {
        Mass::zero()
    } else {
        prefix_mass(v, (n - 1) as nat).plus(v[n - 1])
    }
}

pub open spec fn four_stripes(v: Seq<Mass>, n: int) -> Mass {
    let a = stripe_mass(v, 0, stripe_count(0, n));
    let b = stripe_mass(v, 1, stripe_count(1, n));
    let c = stripe_mass(v, 2, stripe_count(2, n));
    let d = stripe_mass(v, 3, stripe_count(3, n));
    a.plus(b).plus(c.plus(d))
}

proof fn lemma_move_term(a: Mass, b: Mass, x: Mass)
    requires
        a.ideal.wf(),
        b.ideal.wf(),
        x.ideal.wf(),
    ensures
        a.plus(b).ideal.wf(),
        a.plus(x).plus(b) == a.plus(b).plus(x),
        a.plus(b.plus(x)) == a.plus(b).plus(x),
{
    lemma_add(a.ideal, b.ideal);
    lemma_add(x.ideal, b.ideal);
    lemma_add_assoc(a.ideal, b.ideal, x.ideal);
    lemma_add_assoc(a.ideal, x.ideal, b.ideal);
}

proof fn lemma_stripe_next(v: Seq<Mass>, q: int, n: int)
    requires
        0 <= q < 4,
        0 <= n < v.len(),
    ensures
        stripe_mass(v, q, stripe_count(q, n + 1)) == (if (n % 8) / 2 == q {
            stripe_mass(v, q, stripe_count(q, n)).plus(v[n])
        } else {
            stripe_mass(v, q, stripe_count(q, n))
        }),
{
    if (n % 8) / 2 == q {
        assert(stripe_count(q, n + 1) == stripe_count(q, n) + 1);
        assert(stripe_col(q, stripe_count(q, n) as int) == n);
    } else {
        assert(stripe_count(q, n + 1) == stripe_count(q, n));
    }
}

/// Reorder one column at a time. Each step appends to exactly one lane.
pub proof fn lemma_mass_permutation(v: Seq<Mass>, n: nat)
    requires
        n <= v.len(),
        forall|j: int| 0 <= j < n ==> (#[trigger] v[j]).ideal.wf(),
    ensures
        four_stripes(v, n as int) == prefix_mass(v, n),
        forall|q: int|
            0 <= q < 4 ==> (#[trigger] stripe_mass(v, q, stripe_count(q, n as int))).ideal.wf(),
    decreases n,
{
    if n == 0 {
        let z = Cut::point(0real);
        lemma_point(0real);
        lemma_add_zero(z);
    } else {
        let i = n - 1;
        lemma_mass_permutation(v, i as nat);
        let x = v[i];
        assert forall|q: int| 0 <= q < 4 implies (#[trigger] stripe_mass(
            v,
            q,
            stripe_count(q, n as int),
        )).ideal.wf() by {
            lemma_stripe_next(v, q, i);
            lemma_add(stripe_mass(v, q, stripe_count(q, i)).ideal, x.ideal);
        }
        let a = stripe_mass(v, 0, stripe_count(0, i));
        let b = stripe_mass(v, 1, stripe_count(1, i));
        let c = stripe_mass(v, 2, stripe_count(2, i));
        let d = stripe_mass(v, 3, stripe_count(3, i));
        lemma_stripe_next(v, 0, i);
        lemma_stripe_next(v, 1, i);
        lemma_stripe_next(v, 2, i);
        lemma_stripe_next(v, 3, i);
        lemma_move_term(a, b, x);
        lemma_move_term(c, d, x);
        lemma_move_term(a.plus(b), c.plus(d), x);
        if (i % 8) / 2 == 0 {
        } else if (i % 8) / 2 == 1 {
        } else if (i % 8) / 2 == 2 {
        } else {
        }
    }
}

pub proof fn lemma_stripe_equal(v: Seq<Mass>, w: Seq<Mass>, q: int, k: nat)
    requires
        forall|i: int| 0 <= i < k ==> #[trigger] v[stripe_col(q, i)] == w[stripe_col(q, i)],
    ensures
        stripe_mass(v, q, k) == stripe_mass(w, q, k),
    decreases k,
{
    if k > 0 {
        lemma_stripe_equal(v, w, q, (k - 1) as nat);
        assert(v[stripe_col(q, k - 1)] == w[stripe_col(q, k - 1)]);
    }
}

pub open spec fn row_mass(xs: Samples, lo: int, mi: Cut, ws: Seq<int>) -> Seq<Mass> {
    Seq::new(
        ws.len(),
        |i: int|
            Mass {
                exact: Storage::F32.decode(ws[i]),
                ideal: xs.term(lo + i, mi).mass,
                hit: Storage::F32.decode(ws[i]) == 1real,
            },
    )
}

pub proof fn lemma_mass_fold(xs: Samples, lo: int, mi: Cut, ws: Seq<int>, n: nat)
    requires
        xs.wf(),
        mi.wf(),
        0 <= lo,
        n <= ws.len(),
        lo + n <= xs.active.len(),
    ensures
        ({
            let v = row_mass(xs, lo, mi, ws);
            let p = prefix_mass(v, n);
            &&& p.exact == sum_f32_prefix(ws, n)
            &&& p.ideal.wf()
            &&& xs.fold(0, lo, mi).mass.add(p.ideal) == xs.fold(0, lo + n, mi).mass
            &&& (forall|i: int|
                0 <= i < n ==> (#[trigger] v[i]).ideal.wf() && (Storage::F32.decode(ws[i]) == 1real
                    ==> p.hit))
        }),
    decreases n,
{
    reveal(sum_f32_prefix);
    lemma_fold(xs, 0, lo, mi);
    if n == 0 {
        lemma_point(0real);
        lemma_add_zero(xs.fold(0, lo, mi).mass);
    } else {
        let i = n - 1;
        lemma_mass_fold(xs, lo, mi, ws, i as nat);
        lemma_term(xs, lo + i, mi);
        let v = row_mass(xs, lo, mi, ws);
        assert(v[i].ideal == xs.term(lo + i, mi).mass);
        let a = prefix_mass(v, i as nat);
        lemma_add(a.ideal, v[i].ideal);
        lemma_add_assoc(xs.fold(0, lo, mi).mass, a.ideal, v[i].ideal);
        assert(xs.fold(0, lo + n, mi).mass == xs.fold(0, lo + i, mi).mass.add(v[i].ideal));
    }
}

} // verus!
