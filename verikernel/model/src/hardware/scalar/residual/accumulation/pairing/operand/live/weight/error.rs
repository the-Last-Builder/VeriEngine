//! Keep the signed SFU error distinct from the discrepancy between the
//! flushed base-two argument and the independently shifted score. No exact
//! score formation, base conversion, or scaling accuracy is presumed.
use super::*;

verus! {

pub open spec fn accounts(
    arch: TargetArch,
    input: Input,
    step: Step,
    xs: Samples,
    key: int,
    shift: Cut,
    y: Cut,
) -> bool {
    let active = xs.active[key];
    let b = input.range(arch, active);
    let w = Cut::point(Storage::F32.decode(step.weight));
    let ideal = if active {
        ex2::ideal(envelope::flushed(input.argument))
    } else {
        Cut::point(0real)
    };
    let target = xs.term(key, shift).mass;
    let delta = w.sub(ideal).add(ideal.sub(target));
    &&& b.contains(step.weight)
    &&& delta.wf()
    &&& delta == w.sub(target)
    &&& Cut::point(rat_real(b.lo)).sub(target).le(delta)
    &&& delta.le(Cut::point(rat_real(b.hi)).sub(target))
    &&& mismatch(step, xs, key, shift, y) == delta.mul(xs.values[key].sub(y))
}

proof fn split(w: Cut, ideal: Cut, target: Cut)
    requires
        w.wf(),
        ideal.wf(),
        target.wf(),
    ensures
        w.sub(ideal).add(ideal.sub(target)) == w.sub(target),
        w.sub(target).wf(),
{
    lemma_sub(w, ideal);
    lemma_sub(w, target);
    lemma_neg(target);
    lemma_add_assoc(w.sub(ideal), ideal, target.neg());
}

pub proof fn lemma_accounts(
    arch: TargetArch,
    input: Input,
    step: Step,
    xs: Samples,
    key: int,
    shift: Cut,
    y: Cut,
)
    requires
        Storage::F32.finite(input.argument),
        input.range(arch, xs.active[key]).contains(step.weight),
        xs.wf(),
        0 <= key < xs.active.len(),
        shift.wf(),
    ensures
        accounts(arch, input, step, xs, key, shift, y),
{
    hide(envelope::weight::selected_bounds);
    let b = input.range(arch, xs.active[key]);
    let v = Storage::F32.decode(step.weight);
    let w = Cut::point(v);
    let target = xs.term(key, shift).mass;
    sums::lemma_term(xs, key, shift);
    lemma_neg(target);
    lemma_point(v);
    lemma_point(rat_real(b.lo));
    lemma_point(rat_real(b.hi));
    lemma_point_order(rat_real(b.lo), v);
    lemma_point_order(v, rat_real(b.hi));
    lemma_add_order(Cut::point(rat_real(b.lo)), w, target.neg());
    lemma_add_order(w, Cut::point(rat_real(b.hi)), target.neg());
    if xs.active[key] {
        lemma_binary_value(Storage::F32, input.argument);
        ex2::lemma_ideal(envelope::flushed(input.argument));
        split(w, ex2::ideal(envelope::flushed(input.argument)), target);
    } else {
        lemma_point(0real);
        split(w, Cut::point(0real), target);
    }
}

} // verus!
