//! Exact updates in multiply-add operand order. Weights use sample indices;
//! accumulator index zero is the state immediately before visiting `lo`.
use super::*;

verus! {

pub open spec fn exact_update(
    xs: Samples,
    lo: int,
    i: int,
    h: Cut,
    weights: Seq<Cut>,
    mass: Seq<Cut>,
    numerator: Seq<Cut>,
) -> bool {
    let j = i - lo;
    let w = weights[i];
    &&& xs.values[i].wf()
    &&& w == (if xs.active[i] {
        xs.scores[i].sub(h).exp()
    } else {
        Cut::point(0real)
    })
    &&& mass[j + 1] == mass[j].add(w)
    &&& numerator[j + 1] == w.mul(xs.values[i]).add(numerator[j])
}

pub proof fn lemma_updates(
    xs: Samples,
    lo: int,
    hi: int,
    h: Cut,
    weights: Seq<Cut>,
    mass: Seq<Cut>,
    numerator: Seq<Cut>,
)
    requires
        xs.wf(),
        0 <= lo <= hi <= xs.active.len(),
        h.wf(),
        hi <= weights.len(),
        hi - lo < mass.len(),
        hi - lo < numerator.len(),
        mass[0] == Cut::point(0real),
        numerator[0] == Cut::point(0real),
        forall|i: int|
            lo <= i < hi ==> #[trigger] exact_update(xs, lo, i, h, weights, mass, numerator),
    ensures
        ({
            let k = hi - lo;
            let p = Totals { mass: mass[k], numerator: numerator[k] };
            let r = xs.fold(lo, hi, Cut::point(0real));
            &&& p == xs.fold(lo, hi, h)
            &&& p.wf()
            &&& p.mass.above(0real) == xs.has_active(lo, hi)
            &&& !xs.has_active(lo, hi) ==> p == Totals::zero() && p.normalized() == None
            &&& xs.has_active(lo, hi) ==> {
                let q = p.numerator.mul(p.mass.reciprocal());
                &&& p.mass.reciprocal().wf()
                &&& q.wf()
                &&& q == r.numerator.div(r.mass)
                &&& p.normalized() == Some(q)
                &&& r.normalized() == Some(q)
            }
        }),
    decreases hi - lo,
{
    if lo < hi {
        let i = hi - 1;
        let t = xs.term(i, h);
        lemma_updates(xs, lo, i, h, weights, mass, numerator);
        lemma_term(xs, i, h);
        assert(exact_update(xs, lo, i, h, weights, mass, numerator));
        assert(weights[i] == t.mass);
        if !xs.active[i] {
            // Masking zeroes the weight, not the value read by the multiply-add.
            lemma_mul_zero(xs.values[i]);
        }
        assert(weights[i].mul(xs.values[i]) == t.numerator);
        lemma_add(t.numerator, numerator[i - lo]);
    }
    lemma_fold(xs, lo, hi, h);
    if xs.has_active(lo, hi) {
        lemma_normalized(xs, lo, hi, h);
        lemma_reciprocal(xs.fold(lo, hi, h).mass);
        reveal(Cut::div);
    }
}

} // verus!
