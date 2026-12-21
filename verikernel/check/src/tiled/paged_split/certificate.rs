//! The reference numerator tracks the sum of weighted magnitudes. After
//! normalization it is at most one, even when all signed terms cancel.
use super::distance::*;
use super::estimate::*;
use super::number::*;
use super::projection::*;
use super::wiring::*;
use super::{composition, partition, reference, values};
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::verigraph::GraphCertificate;
use verimath_model::number::*;

verus! {

pub const ONE: CoreDy = CoreDy { m: 1, e: 0 };

pub const ZERO: CoreDy = CoreDy { m: 0, e: 0 };

pub const ERROR: CoreDy = CoreDy { m: 1, e: -4i64 };

pub const ENVELOPE: CoreErrorEnvelope = CoreErrorEnvelope {
    ideal_lo: CoreDy { m: -1i128, e: 0 },
    ideal_hi: ONE,
    mag_lo: ZERO,
    mag_hi: ONE,
    exact_rel: ZERO,
    exact_abs: ERROR,
    mag_rel: ZERO,
    mag_abs: ERROR,
    max_abs_err: ERROR,
};

proof fn constants()
    ensures
        env_wf(ENVELOPE),
        real_dy(ENVELOPE.ideal_lo) == -1real,
        real_dy(ENVELOPE.ideal_hi) == 1real,
        real_dy(ENVELOPE.mag_lo) == 0real,
        real_dy(ENVELOPE.max_abs_err) == 1real / 16real,
{
    let e = ENVELOPE;
    lemma_dy_scale(e.ideal_lo);
    lemma_dy_scale(e.ideal_hi);
    lemma_dy_scale(e.mag_lo);
    lemma_dy_scale(e.max_abs_err);
    reveal(vstd::arithmetic::power::pow);
    assert(two(0) == 1real && two(-4) == 1real / 16real) by (compute);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    assert(env_wf(ENVELOPE)) by (compute);
}

proof fn scale(h: Cut, x: Cut, m: Cut)
    requires
        bounded(x, 1real),
        m.wf(),
        x.abs().le(m),
        m.le(pt(1real)),
        near(h, x, 1real / 16real),
    ensures
        cut_env_sound(ENVELOPE, h, x, m),
{
    constants();
    enclosure(x, 1real);
    lemma_abs(x);
    lemma_point(0real);
    lemma_point(1real);
    lemma_point(-1real);
    lemma_point(1real / 16real);
    assert(!pt(1real).above(1real));
    assert(!pt(-1real).below(-1real));
    assert(pt(0real).le(x.abs()));
    assert(!m.below(0real));
    lemma_mul_zero(x.abs());
    lemma_mul_zero(m);
    lemma_add(pt(0real), pt(1real / 16real));
    lemma_add_zero(pt(1real / 16real));
    assert(!x.above(1real));
    assert(!x.below(-1real));
    assert(!m.above(1real));
    assert(pt(0real).mul(m).add(pt(1real / 16real)) == pt(1real / 16real));
    assert(pt(0real).mul(x.abs()).add(pt(1real / 16real)) == pt(1real / 16real));
}

pub open spec fn contains(e: CoreErrorEnvelope, r: Run, p: Shape) -> bool {
    let v = reference::output(&r.x.c.r, r.x.inp, p, 0);
    let q = quantity::Quantity::read(v);
    &&& q is Some
    &&& cut_env_sound(e, pt(val((r.view().bits)(5, p))), q->Some_0.x, q->Some_0.mag)
}

proof fn output(r: Run, p: Shape)
    requires
        r.valid(),
        r.x.cell(p),
    ensures
        contains(ENVELOPE, r, p),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    composition::result(r, p);
    let x = r.x;
    partition::whole(x, p);
    let v = reference::output(&x.c.r, x.inp, p, 0);
    assert(x.whole(p).expression(&x.c.r, 5) == v);
    assert(values::magnitude(v).le(pt(1real)));
    scale(pt(val((r.view().bits)(5, p))), x.pair(p).out(), values::magnitude(v));
}

pub open spec fn describes(cert: GraphCertificate, c: Chain) -> bool {
    &&& c.wired() && graph_satisfied(&c.r, &c.g)
    &&& cert.call_count == c.g.calls@.len() && cert.slot_count == c.g.slots@.len()
    &&& cert.verified_outputs@ == seq![5u32] && cert.verified_states@.len() == 0
    &&& cert.output_envelopes@ == seq![(5u32, ENVELOPE)]
    &&& env_wf(ENVELOPE)
    &&& forall|r: Run, p: Shape|
        r.x.c == c && r.valid() && r.x.cell(p) ==> #[trigger] contains(ENVELOPE, r, p)
}

pub(super) fn summarize(r: &OpSpec, g: &GraphSpec) -> (cert: GraphCertificate)
    requires
        (Chain { r: *r, g: *g }).wired(),
    ensures
        describes(cert, Chain { r: *r, g: *g }),
{
    hide(well_formed);
    hide(graph_well_formed);
    hide(spec_valid);
    hide(eval_node);
    hide(eval_node_ideal);
    proof {
        constants();
        composition::satisfied(Chain { r: *r, g: *g });
        assert forall|u: Run, p: Shape| u.valid() && u.x.cell(p) implies #[trigger] contains(
            ENVELOPE,
            u,
            p,
        ) by {
            output(u, p);
        }
    }
    let mut outputs = Vec::new();
    outputs.push(5u32);
    let mut bounds = Vec::new();
    bounds.push((5u32, ENVELOPE));
    GraphCertificate {
        call_count: g.calls.len(),
        slot_count: g.slots.len(),
        verified_outputs: outputs,
        verified_states: Vec::new(),
        output_envelopes: bounds,
    }
}

} // verus!
