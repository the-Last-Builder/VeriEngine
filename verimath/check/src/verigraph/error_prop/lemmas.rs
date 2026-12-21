//! Witness, local-environment, dimension, and real-value soundness lemmas.
use super::super::compose::*;
use super::super::cut_env::*;
use super::super::lemmas::*;
use super::super::rounding_err::*;
use super::super::types::*;
use super::super::well_formed::*;
use super::super::witness::*;
use super::spec::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use crate::numerics::policy::policy_at;
use crate::numerics::*;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::graph::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_witness_abs_real_ideal(ar: AbsReal, vc: Value, vi: Value)
    requires
        abs_real_sound(ar, vc, vi),
    ensures
        abs_val_ideal_sound(AbsVal::Real(ar), vi),
{
    reveal(abs_real_witness_ok);
    let av = AbsVal::Real(ar);
    assert(av is Real && av->Real_0 == ar);
    assert(abs_real_witness_ok(av->Real_0, vc, vi));
    assert(exists|v: Value| #[trigger] abs_real_witness_ok(av->Real_0, v, vi));
}

pub(super) proof fn lemma_extract_abs_real_witness(ar: AbsReal, vi: Value) -> (vc: Value)
    requires
        abs_val_ideal_sound(AbsVal::Real(ar), vi),
    ensures
        abs_real_sound(ar, vc, vi),
{
    reveal(abs_real_witness_ok);
    choose|vc: Value| #[trigger] abs_real_witness_ok(ar, vc, vi)
}

pub(super) proof fn lemma_exact_point_abs_real_sound(
    x: real,
    lo: CoreDy,
    hi: CoreDy,
    mag: CoreDy,
    env: CoreErrorEnvelope,
)
    requires
        real_dy(lo) <= x <= real_dy(hi),
        real_dy(mag) >= 0real,
        -real_dy(mag) <= real_dy(lo),
        real_dy(hi) <= real_dy(mag),
        env == make_flat_env_spec(lo, hi, mag, CoreDy { m: 0, e: 0 }),
    ensures
        abs_real_sound(
            AbsReal { env, conc_mag_hi: mag, exact_zero_err: true },
            Value::Real(exact(x)),
            Value::Real(exact(x)),
        ),
        Quantity::read(Value::Real(exact(x))) is Some,
        Quantity::read(Value::Real(exact(x)))->Some_0.valid(),
        Quantity::read(Value::Real(exact(x)))->Some_0.mag == Quantity::read(
            Value::Real(exact(x)),
        )->Some_0.x.abs(),
{
    lemma_dy_zero_real();
    cut_proofs::lemma_point(x);
    cut_proofs::lemma_point(abs(x));
    lemma_abs_point(x);
    limits_proofs::lemma_point_order(abs(x), abs(x));
    cut_proofs::lemma_point(real_dy(lo));
    cut_proofs::lemma_point(real_dy(hi));
    cut_proofs::lemma_point(real_dy(mag));
    limits_proofs::lemma_point_order(real_dy(lo), x);
    limits_proofs::lemma_point_order(x, real_dy(hi));
    lemma_cut_in_range_iff(Cut::point(x), real_dy(lo), real_dy(hi));
    assert(abs(x) <= real_dy(mag));
    limits_proofs::lemma_point_order(abs(x), real_dy(mag));
    lemma_cut_in_range_iff(Cut::point(abs(x)), 0real, real_dy(mag));
    lemma_cut_self_sub_zero(Cut::point(x));
    lemma_flat_env_sound(env, Cut::point(x), Cut::point(x), Cut::point(abs(x)));
}

pub(super) proof fn lemma_abs_val_valid(av: AbsVal, vc: Value, vi: Value)
    requires
        abs_val_sound(av, vc, vi),
    ensures
        value_valid(vc),
        value_valid(vi),
{
    match av {
        AbsVal::Int(_) | AbsVal::Bool(_) => {},
        AbsVal::Real(_) => {
            match vc {
                Value::Real(n) => {
                    lemma_abs_point(n.x);
                    limits_proofs::lemma_point_order(abs(n.x), n.mag);
                },
                _ => {},
            }
            match vi {
                Value::Real(n) => {
                    lemma_abs_point(n.x);
                    limits_proofs::lemma_point_order(abs(n.x), n.mag);
                },
                _ => {},
            }
        },
    }
}

pub(super) proof fn lemma_abs_val_ideal_valid(av: AbsVal, vi: Value)
    requires
        abs_val_ideal_sound(av, vi),
    ensures
        value_valid(vi),
{
    match av {
        AbsVal::Int(_) | AbsVal::Bool(_) => {},
        AbsVal::Real(ar) => {
            let vc = lemma_extract_abs_real_witness(ar, vi);
            lemma_abs_val_valid(AbsVal::Real(ar), vc, vi);
        },
    }
}

pub(super) proof fn lemma_abs_sum_scaled_valid(b: AbsReal, n: int, vc: Value, vi: Value)
    requires
        abs_sum_scaled(b, n, vc, vi),
    ensures
        value_valid(vc),
        value_valid(vi),
{
    match vc {
        Value::Real(num) => {
            lemma_abs_point(num.x);
            limits_proofs::lemma_point_order(abs(num.x), num.mag);
        },
        _ => {},
    }
    match vi {
        Value::Real(num) => {
            lemma_abs_point(num.x);
            limits_proofs::lemma_point_order(abs(num.x), num.mag);
        },
        _ => {},
    }
}

pub(super) proof fn lemma_push_abs_local(
    abs_locals: Seq<AbsVal>,
    lc: Seq<Value>,
    li: Seq<Value>,
    av: AbsVal,
    vc: Value,
    vi: Value,
)
    requires
        abs_locals_sound(abs_locals, lc, li),
        abs_val_sound(av, vc, vi),
    ensures
        abs_locals_sound(abs_locals.push(av), seq![vc] + lc, seq![vi] + li),
{
    let a2 = abs_locals.push(av);
    let lc2 = seq![vc] + lc;
    let li2 = seq![vi] + li;
    assert forall|d: int| 0 <= d < a2.len() implies abs_val_sound(
        #[trigger] a2[a2.len() - 1 - d],
        lc2[d],
        li2[d],
    ) by {
        if d == 0 {
            assert(a2[a2.len() - 1] == av);
        } else {
            assert(a2[a2.len() - 1 - d] == abs_locals[abs_locals.len() - 1 - (d - 1)]);
            assert(lc2[d] == lc[d - 1] && li2[d] == li[d - 1]);
        }
    };
}

pub(super) proof fn lemma_push_abs_local_ideal(
    abs_locals: Seq<AbsVal>,
    li: Seq<Value>,
    av: AbsVal,
    vi: Value,
)
    requires
        abs_locals_ideal_sound(abs_locals, li),
        abs_val_ideal_sound(av, vi),
    ensures
        abs_locals_ideal_sound(abs_locals.push(av), seq![vi] + li),
{
    let a2 = abs_locals.push(av);
    let li2 = seq![vi] + li;
    assert forall|d: int| 0 <= d < a2.len() implies abs_val_ideal_sound(
        #[trigger] a2[a2.len() - 1 - d],
        li2[d],
    ) by {
        if d == 0 {
            assert(a2[a2.len() - 1] == av);
        } else {
            assert(a2[a2.len() - 1 - d] == abs_locals[abs_locals.len() - 1 - (d - 1)]);
            assert(li2[d] == li[d - 1]);
        }
    };
}

pub(super) proof fn lemma_dim_covers_ok(call_b: DimBound, ref_b: DimBound, d: int)
    requires
        dim_bound_covers(call_b, ref_b),
        ref_b.multiple_of > 0,
        ref_b.min as int <= d && d <= ref_b.max as int,
        d % (ref_b.multiple_of as int) == 0,
    ensures
        call_b.min as int <= d && d <= call_b.max as int,
        d % (call_b.multiple_of as int) == 0,
{
    if ref_b.min == ref_b.max && ref_b.min % call_b.multiple_of == 0 {
        assert(d == ref_b.min as int);
    } else {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d, ref_b.multiple_of as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
            ref_b.multiple_of as int,
            call_b.multiple_of as int,
        );
        let q1 = d / (ref_b.multiple_of as int);
        let q2 = (ref_b.multiple_of as int) / (call_b.multiple_of as int);
        assert(d == (call_b.multiple_of as int) * (q2 * q1)) by (nonlinear_arith)
            requires
                d == (ref_b.multiple_of as int) * q1,
                ref_b.multiple_of as int == (call_b.multiple_of as int) * q2,
        ;
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(q2 * q1, call_b.multiple_of as int);
    }
}

pub(super) proof fn lemma_call_ideal_dims_ok(
    ref_spec: &OpSpec,
    graph: &GraphSpec,
    ci: int,
    inp: &InputState,
)
    requires
        graph_well_formed(ref_spec, graph),
        0 <= ci < graph.calls@.len(),
        input_valid(ref_spec, inp),
    ensures
        dim_env_ok(graph.calls@[ci].spec.domain.dims@, call_ideal_dims(graph, inp, ci)),
{
    let call = &graph.calls@[ci];
    assert(call_well_formed(ref_spec, graph, ci));
    assert forall|d: int| 0 <= d < call.spec.domain.dims@.len() implies {
        let db = call.spec.domain.dims@[d];
        let v = #[trigger] call_ideal_dims(graph, inp, ci)(d as u32);
        db.min as int <= v && v <= db.max as int && v % (db.multiple_of as int) == 0
    } by {
        let rd = call.binding.dims@[d];
        assert(dim_assignment_ok(ref_spec, inp, rd as int));
        lemma_dim_covers_ok(
            call.spec.domain.dims@[d],
            ref_spec.domain.dims@[rd as int],
            (inp.dims)(rd),
        );
    };
}

pub(super) proof fn lemma_ideal_slot_abs_witness(
    tr: SlotTrack,
    ideal_mag: CoreDy,
    conc_mag_hi: CoreDy,
    iv: Value,
)
    requires
        0real <= real_dy(tr.env.max_abs_err),
        0real <= real_dy(tr.env.exact_rel) && 0real <= real_dy(tr.env.exact_abs),
        0real <= real_dy(tr.env.mag_rel) && 0real <= real_dy(tr.env.mag_abs),
        0real <= real_dy(ideal_mag),
        -real_dy(ideal_mag) <= real_dy(tr.env.ideal_lo),
        real_dy(tr.env.ideal_hi) <= real_dy(ideal_mag),
        real_dy(ideal_mag) <= real_dy(conc_mag_hi),
        Quantity::read(iv) is Some,
        Quantity::read(iv)->Some_0.valid(),
        !Quantity::read(iv)->Some_0.x.below(real_dy(tr.env.ideal_lo)),
        !Quantity::read(iv)->Some_0.x.above(real_dy(tr.env.ideal_hi)),
        !Quantity::read(iv)->Some_0.mag.below(real_dy(tr.env.mag_lo)),
        !Quantity::read(iv)->Some_0.mag.above(real_dy(tr.env.mag_hi)),
        tr.exact_zero_err ==> Quantity::read(iv)->Some_0.mag == Quantity::read(iv)->Some_0.x.abs(),
    ensures
        abs_val_ideal_sound(
            AbsVal::Real(AbsReal { env: tr.env, conc_mag_hi, exact_zero_err: tr.exact_zero_err }),
            iv,
        ),
{
    let qi = Quantity::read(iv)->Some_0;
    lemma_abs(qi.x);
    let qc = Quantity { x: qi.x, mag: qi.x.abs() };
    let vc = Value::Completed(qc);
    quantity_proofs::lemma_value(qc);
    lemma_cut_self_sub_zero(qi.x);
    cut_proofs::lemma_point(0real);
    cut_proofs::lemma_point(real_dy(tr.env.max_abs_err));
    cut_proofs::lemma_point(real_dy(tr.env.exact_rel));
    cut_proofs::lemma_point(real_dy(tr.env.exact_abs));
    cut_proofs::lemma_point(real_dy(tr.env.mag_rel));
    cut_proofs::lemma_point(real_dy(tr.env.mag_abs));
    cut_proofs::lemma_point(real_dy(ideal_mag));
    cut_proofs::lemma_point(real_dy(conc_mag_hi));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.max_abs_err));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.exact_rel));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.exact_abs));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.mag_rel));
    limits_proofs::lemma_point_order(0real, real_dy(tr.env.mag_abs));
    limits_proofs::lemma_point_order(real_dy(ideal_mag), real_dy(conc_mag_hi));
    lemma_mul(Cut::point(real_dy(tr.env.exact_rel)), qi.x.abs());
    lemma_add(
        Cut::point(real_dy(tr.env.exact_rel)).mul(qi.x.abs()),
        Cut::point(real_dy(tr.env.exact_abs)),
    );
    lemma_add_order(
        Cut::point(0real),
        Cut::point(real_dy(tr.env.exact_rel)).mul(qi.x.abs()),
        Cut::point(real_dy(tr.env.exact_abs)),
    );
    lemma_add(Cut::point(0real), Cut::point(real_dy(tr.env.exact_abs)));
    lemma_add_zero(Cut::point(real_dy(tr.env.exact_abs)));
    assert(qi.mag.nonnegative()) by {
        assert(qi.x.abs().nonnegative());
    };
    lemma_mul(Cut::point(real_dy(tr.env.mag_rel)), qi.mag);
    lemma_add(Cut::point(real_dy(tr.env.mag_rel)).mul(qi.mag), Cut::point(real_dy(tr.env.mag_abs)));
    lemma_add_order(
        Cut::point(0real),
        Cut::point(real_dy(tr.env.mag_rel)).mul(qi.mag),
        Cut::point(real_dy(tr.env.mag_abs)),
    );
    lemma_add(Cut::point(0real), Cut::point(real_dy(tr.env.mag_abs)));
    lemma_add_zero(Cut::point(real_dy(tr.env.mag_abs)));
    lemma_cut_abs_le_from_bounds(
        qi.x,
        real_dy(tr.env.ideal_lo),
        real_dy(tr.env.ideal_hi),
        real_dy(ideal_mag),
    );
    let ar = AbsReal { env: tr.env, conc_mag_hi, exact_zero_err: tr.exact_zero_err };
    lemma_witness_abs_real_ideal(ar, vc, iv);
}

pub(super) proof fn lemma_neg_dy_real(mf: CoreDy, neg_mf: CoreDy)
    requires
        neg_mf.m == -mf.m,
        neg_mf.e == mf.e,
    ensures
        real_dy(neg_mf) == -real_dy(mf),
{
    value_proofs::lemma_dy_scale(mf);
    value_proofs::lemma_dy_scale(neg_mf);
    assert(real_dy(neg_mf) == -real_dy(mf)) by (nonlinear_arith)
        requires
            real_dy(mf) == (mf.m as real) * two(mf.e as int),
            real_dy(neg_mf) == ((-mf.m) as real) * two(mf.e as int),
    ;
}

} // verus!
