//! Compare the selected uncast word with the independent mass at the
//! decoded maximum. The maximum itself need not equal an ideal score.
use super::*;
use envelope::shift::drift;
use verimath_model::analysis::exponential::variation;

verus! {

// Transport closed native endpoints through a completed translation.
proof fn translate(x: Cut, a: real, b: real, d: real)
    requires
        x.wf(),
    ensures
        Cut::point(a).le(x) == Cut::point(a + d).le(x.add(Cut::point(d))),
        x.le(Cut::point(b)) == x.add(Cut::point(d)).le(Cut::point(b + d)),
        x.add(Cut::point(d)) == Cut::point(d).add(x),
{
    lemma_point(a);
    lemma_point(b);
    lemma_point(d);
    lemma_add(x, Cut::point(d));
    lemma_add_points(a, d);
    lemma_add_points(b, d);
    lemma_add_order(Cut::point(a), x, Cut::point(d));
    lemma_add_order(x, Cut::point(b), Cut::point(d));
}

proof fn gap(x: Cut, y: Cut, lo: real, hi: real, h: real)
    requires
        x.wf(),
        y.wf(),
        Cut::point(lo).le(y),
        y.le(Cut::point(hi)),
        Cut::point(hi - h).le(x),
        x.le(Cut::point(lo + h)),
    ensures
        x.sub(y).abs().le(Cut::point(h)),
{
    let e = x.sub(y);
    lemma_sub(x, y);
    translate(y, lo, hi, h);
    translate(y, lo, hi, -h);
    lemma_point(h);
    lemma_point(-h);
    lemma_add_order(e, Cut::point(h), y);
    lemma_add_order(Cut::point(-h), e, y);
    assert(Cut::point(-h).le(e) && e.le(Cut::point(h)));
    lemma_neg(e);
    lemma_neg_order(e, h);
    lemma_endpoints(e, -h);
    lemma_endpoints(e.neg(), h);
}

proof fn argument_gap(x: Shift, j: int, score: Cut)
    requires
        x.ready(32real),
        x.scale == drift::log2_e_word(),
        0 <= j < x.scores.len(),
        x.active[j],
        rows::bracket(score, x.scores[j]),
    ensures
        ({
            let z = Cut::point(rat_real(envelope::flushed(x.argument(j)))).mul(
                Cut::point(2real).log(),
            );
            let t = score.sub(center(x));
            &&& z.wf() && t.wf()
            &&& z.sub(t).abs().le(Cut::point(1real / 2048real))
        }),
{
    hide(Shift::ready);
    drift::lemma_drift(x, j);
    assert(x.source(j) == x.scores[j]);
    let a = Storage::F32.decode(x.scores[j]);
    let m = Storage::F32.decode(x.maximum());
    let d = a - m;
    let h = drift::allowance();
    let z = Cut::point(rat_real(envelope::flushed(x.argument(j)))).mul(Cut::point(2real).log());
    lemma_endpoints(z, d - h);
    lemma_endpoints(z, d + h);
    lemma_endpoints(score, a - h);
    lemma_endpoints(score, a + h);
    lemma_point(m);
    lemma_sub(score, center(x));
    translate(score.sub(center(x)), d - h, d + h, m);
    gap(z, score.sub(center(x)), d - h, d + h, 2real * h);
}

// Invert the SFU error around the issued value, then enlarge both
// endpoints by the relative variation. No division by the weight: a
// flushed zero is still covered by the absolute allowance.
proof fn charge(z: Cut, t: Cut, w: real)
    requires
        z.wf(),
        t.wf(),
        w >= 0real,
        z.sub(t).abs().le(Cut::point(1real / 2048real)),
        z.exp().sub(Cut::point(w)).abs().le(Cut::point(w / 1024real + 1real / 8388608real)),
    ensures
        Cut::point(w).sub(t.exp()).abs().le(Cut::point(w / 256real + 1real / 1048576real)),
{
    variation::lemma_exp_variation(z, t);
    let u = z.exp();
    let d = w / 1024real + 1real / 8388608real;
    let e = u.sub(Cut::point(w));
    lemma_point(w);
    lemma_point(0real);
    lemma_sub(u, Cut::point(w));
    lemma_abs(e);
    lemma_neg(e);
    lemma_order(e, Cut::point(0real));
    lemma_order(e.neg(), Cut::point(0real));
    assert(e.le(e.abs()) && e.neg().le(e.abs()));
    lemma_endpoints(e.neg(), d);
    lemma_neg_order(e, d);
    lemma_endpoints(e, -d);
    translate(e, -d, d, w);
    assert(Cut::point(w - d).le(u) && u.le(Cut::point(w + d)));
    let l = 1real - 1real / 1024real;
    let r = 1real + 1real / 1024real;
    lemma_point(l);
    lemma_point(r);
    lemma_point_order(0real, l);
    lemma_point_order(0real, r);
    lemma_point(w - d);
    lemma_point(w + d);
    lemma_mul_order(Cut::point(w - d), u, Cut::point(l));
    lemma_mul_order(u, Cut::point(w + d), Cut::point(r));
    lemma_mul_points(w - d, l);
    lemma_mul_points(w + d, r);
    let lo = (w - d) * l;
    let hi = (w + d) * r;
    let h = w / 256real + 1real / 1048576real;
    assert(hi - h <= w <= lo + h) by (nonlinear_arith)
        requires
            w >= 0real,
            hi == (w + d) * (1real + 1real / 1024real),
            lo == (w - d) * (1real - 1real / 1024real),
            d == w / 1024real + 1real / 8388608real,
            h == w / 256real + 1real / 1048576real,
    ;
    lemma_point_order(hi - h, w);
    lemma_point_order(w, lo + h);
    gap(Cut::point(w), t.exp(), lo, hi, h);
}

proof fn active(x: Shift, j: int, score: Cut, word: int)
    requires
        x.ready(32real),
        x.scale == drift::log2_e_word(),
        0 <= j < x.scores.len(),
        x.active[j],
        rows::bracket(score, x.scores[j]),
        x.shifted(j),
        ex2_approx_ftz_f32(x.arch, x.argument(j)).allows(word),
    ensures
        ({
            let w = Storage::F32.decode(word);
            &&& Storage::F32.finite(word)
            &&& 0real <= w <= 129real / 128real
            &&& Cut::point(w).sub(score.sub(center(x)).exp()).abs().le(
                Cut::point(w / 256real + 1real / 1048576real),
            )
        }),
{
    hide(Shift::ready);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    argument_gap(x, j, score);
    let a = x.argument(j);
    let q = envelope::flushed(a);
    lemma_binary_value(Storage::F32, a);
    assert(rat_real(rat_zero()) == 0real) by (compute);
    lemma_rat_abs(q);
    assert(q.num <= 0);
    envelope::weight::precision::lemma_precision(x.arch, a, word);
    charge(
        Cut::point(rat_real(q)).mul(Cut::point(2real).log()),
        score.sub(center(x)),
        Storage::F32.decode(word),
    );
}

/// The word consumed by both updates is compared to this visit's mass,
/// not to a fresh SFU outcome or a rounded version of the exact score.
pub proof fn lemma_precision(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    j: int,
    y: Cut,
)
    requires
        s.ready(r, e, row, b, x),
        0 <= j < row.time,
        f.rows(r).len() == f.steps(r).len() == row.time,
        issued(r, e, row, b, s, f, x, j, y),
    ensures
        ({
            let xs = b.samples(e, row);
            let word = f.steps(r)[j].weight;
            let w = Storage::F32.decode(word);
            let mass = xs.term(j, center(x)).mass;
            &&& Storage::F32.finite(word)
            &&& 0real <= w <= 129real / 128real
            &&& xs.active[j] ==> Cut::point(w).sub(mass).abs().le(
                Cut::point(w / 256real + 1real / 1048576real),
            )
            &&& !xs.active[j] ==> word == 0 && w == 0real && mass == Cut::point(0real)
        }),
{
    hide(Shift::ready);
    hide(Shift::shifted);
    hide(maximum::Pass::wired);
    hide(Definition::word);
    hide(Definition::reaches);
    hide(argument::Wiring::fetched);
    hide(argument::Wiring::executed);
    hide(predicate::aligned);
    hide(weight::Input::prepared);
    hide(weight::Input::issued);
    hide(weight::Input::linked);
    hide(weight::update);
    hide(weight::error::accounts);
    hide(envelope::RationalRange::contains);
    hide(ex2_approx_ftz_f32);
    hide(Run::fetched);
    hide(execution::steps);
    let xs = b.samples(e, row);
    let word = f.steps(r)[j].weight;
    if xs.active[j] {
        assert(rows::correlated(r, s.first, s.second, j, xs.scores[j], x.scores[j]));
        active(x, j, xs.scores[j], word);
    } else {
        assert(word == 0);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    }
}

// A masked key cannot pass through a unit raw exponent. Conversely a
// unit ideal mass cannot disappear into the active FTZ allowance.
proof fn reversed_selection(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    j: int,
    y: Cut,
)
    requires
        s.ready(r, e, row, b, x),
        0 <= j < row.time,
        f.rows(r).len() == f.steps(r).len() == row.time,
        ({
            let xs = b.samples(e, row);
            let word = f.steps(r)[j].weight;
            if xs.active[j] {
                word == 0 && xs.term(j, center(x)).mass == Cut::point(1real)
            } else {
                word == 0x3f800000
            }
        }),
    ensures
        !issued(r, e, row, b, s, f, x, j, y),
{
    hide(Schedule::ready);
    hide(issued);
    hide(execution::steps);
    if issued(r, e, row, b, s, f, x, j, y) {
        lemma_precision(r, e, row, b, s, f, x, j, y);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0) == 0real) by (compute);
        lemma_add_points(1real, 0real);
        lemma_add_points(0real, -1real);
        lemma_abs_point(-1real);
        lemma_point_order(1real, 1real / 1048576real);
    }
}

} // verus!
