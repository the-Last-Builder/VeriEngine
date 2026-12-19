//! From ordered uncast updates and active weight errors to either typed store.
use super::*;
use crate::hardware::scalar::residual::accumulation::{
    pairing::precision as charges_by_key, precision as history,
};

verus! {

/// The ideal quotient uses the unshifted fold. Only the error comparison
/// uses the common shift; the denominator reserve comes from an actual word.
pub proof fn lemma_tail(
    arch: TargetArch,
    steps: Seq<Step>,
    xs: Samples,
    n: int,
    shift: Cut,
    y: Cut,
    tail: Tail,
    tolerance: Cut,
)
    requires
        ordered(arch, steps, xs, 0, n),
        history::bounded(steps),
        xs.has_active(0, n),
        shift.wf(),
        ({
            let ideal = xs.fold(0, n, Cut::point(0real));
            y == ideal.numerator.div(ideal.mass)
        }),
        exists|i: int| 0 <= i < n && #[trigger] steps[i].weight == 0x3f800000,
        forall|i: int|
            0 <= i < n && xs.active[i] ==> {
                let w = Storage::F32.decode(#[trigger] steps[i].weight);
                Cut::point(w).sub(xs.term(i, shift).mass).abs().le(
                    Cut::point(w / 256real + 1real / 1048576real),
                )
            },
        tolerance.wf(),
        Cut::point(49real / 1000real).le(tolerance),
    ensures
        y.wf(),
        y.abs().le(Cut::point(1real)),
        xs.fold(0, n, Cut::point(0real)).normalized() == Some(y),
        ({
            let p = at(steps, n);
            let d = Storage::F32.decode(p.mass);
            let inherited = tail.inherited(arch, p, tolerance);
            &&& Storage::F32.finite(p.mass) && Storage::F32.finite(p.numerator)
            &&& 63real / 64real <= d <= 512real
            &&& abs(Storage::F32.decode(p.numerator)) <= d + 1real / 32real
            &&& signed(steps, n, y).wf()
            &&& signed(steps, n, y).abs().le(Cut::point(d / 25real))
            &&& tail.in_range(arch, p)
            &&& inherited.wf()
            &&& budget(arch, steps, y, inherited)
        }),
{
    hide(signed);
    hide(budget);
    hide(Tail::in_range);
    hide(Step::error);
    hide(Step::allowed);
    let one = Cut::point(1real);
    lemma_point(0real);
    lemma_point(1real);
    assert forall|i: int| 0 <= i < n && #[trigger] xs.active[i] implies xs.values[i].abs().le(
        one,
    ) by {
        let v = Storage::F32.decode(steps[i].value);
        lemma_abs_point(v);
        lemma_point_order(abs(v), 1real);
    }
    sums::range::lemma_fold_bound(xs, 0, n, Cut::point(0real), one);
    lemma_add_points(1real, 1real);
    assert forall|i: int| 0 <= i < steps.len() implies charges_by_key::local(
        #[trigger] steps[i],
        at(steps, i),
        xs,
        i,
        shift,
        y,
    ) by {
        history::lemma_step_bound(arch, steps, i, y);
        if xs.active[i] {
            sums::range::lemma_difference_bound(xs.values[i], y, one);
        }
    }
    assert(history::has_one(steps, n)) by {
        let i = choose|i: int| 0 <= i < n && #[trigger] steps[i].weight == 0x3f800000;
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0x3f800000) == 1real) by (compute);
        assert(Storage::F32.decode(steps[i].weight) == 1real);
    }
    history::lemma_prefix_bound(arch, steps, n);
    let f = |i: int| history::exact_mass(steps, i);
    assert forall|i: int| 0 <= i < steps.len() implies f(i + 1) == f(i) + Storage::F32.decode(
        #[trigger] steps[i].weight,
    ) by {}
    charges_by_key::lemma_precision(arch, steps, xs, 0, n, shift, y, f);
    lemma_budget(arch, steps, y, tail, tolerance);
}

} // verus!
