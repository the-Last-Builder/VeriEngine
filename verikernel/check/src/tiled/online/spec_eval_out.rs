//! Row-sample well-formedness and output storage tolerance bridge lemmas.
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::model_proofs::opspec::*;
use verimath_check::model_proofs::rounding::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{OpSpec, Storage, TolerancePolicy, ToleranceScale};
use verimath_model::rounding::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Prove `row_samples` is well-formed, bounded by `1real`, has active witness `j = i`,
/// and `exact0.normalized()` exists with `|y| <= 1real`.
pub proof fn lemma_row_samples_wf(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    b_flat: int,
    head: int,
    i: int,
    comp: int,
)
    requires
        spec.mask.well_formed(),
        spec.heads > 0 && spec.kv_heads > 0 && spec.per_group > 0,
        spec.heads as int == (spec.kv_heads as int) * (spec.per_group as int),
        (spec.q_buf as int) < s.domain.buffers@.len(),
        (spec.k_buf as int) < s.domain.buffers@.len(),
        (spec.v_buf as int) < s.domain.buffers@.len(),
        0 <= head < spec.heads as int,
        0 <= i < spec.seq_dim.eval(inp),
        0 <= comp < 128,
        0 <= b_flat,
        ({
            let seq_len = spec.seq_dim.eval(inp);
            let group = head / (spec.per_group as int);
            forall|j: int|
                0 <= j < seq_len ==> {
                    let bits = #[trigger] v_entry_bits(s, inp, spec, b_flat, group, comp, j);
                    Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
                }
        }),
    ensures
        ({
            let seq_len = spec.seq_dim.eval(inp);
            let xs = row_samples(s, inp, spec, b_flat, head, i, comp);
            let exact0 = xs.fold(0, seq_len, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& xs.wf()
            &&& xs.active[i]
            &&& xs.has_active(0, seq_len)
            &&& exact0.normalized() == Some(y)
            &&& y.wf()
            &&& y.abs().le(Cut::point(1real))
        }),
{
    let seq_len = spec.seq_dim.eval(inp);
    let xs = row_samples(s, inp, spec, b_flat, head, i, comp);
    let r = Cut::point(128real).sqrt();
    lemma_point(128real);
    lemma_point(0real);
    lemma_point(1real);
    limits::lemma_point_order(0real, 128real);
    root::lemma_sqrt(Cut::point(128real));
    root::lemma_square_order(r, 0real);
    positive::lemma_reciprocal(r);
    assert(xs.wf()) by {
        assert forall|j: int| 0 <= j < seq_len implies (#[trigger] xs.scores[j]).wf()
            && xs.values[j].wf() by {
            let group = head / (spec.per_group as int);
            let q_row = (b_flat * (spec.heads as int) + head) * seq_len + i;
            let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
            let dot = flat_dot_real(
                inp,
                spec.q_buf as int,
                spec.k_buf as int,
                buffer_shape(s, inp, spec.q_buf as int),
                buffer_shape(s, inp, spec.k_buf as int),
                q_row,
                k_row,
                128,
            );
            lemma_point(dot);
            ring::lemma_mul(Cut::point(dot), r.reciprocal());
            let v_sh = buffer_shape(s, inp, spec.v_buf as int);
            let bits = old_bits(inp, spec.v_buf as int, coord(v_sh, k_row * 128 + comp));
            lemma_point(Storage::Bf16.decode(bits));
        }
    }
    assert(xs.active[i]);
    assert(xs.has_active(0, seq_len));
    assert forall|j: int| 0 <= j < seq_len && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        let group = head / (spec.per_group as int);
        let bits = v_entry_bits(s, inp, spec, b_flat, group, comp, j);
        ring::quotient::lemma_abs_point(Storage::Bf16.decode(bits));
        limits::lemma_point_order(abs(Storage::Bf16.decode(bits)), 1real);
    }
    weighted_range::lemma_fold_bound(xs, 0, seq_len, Cut::point(0real), Cut::point(1real));
}

/// Prove `reference_value_defined(dtype, ref_v)` directly from `denotes(ref_v, y)`.
pub proof fn lemma_denotes_defined(dtype: Storage, ref_v: Value, y: Cut)
    requires
        dtype is Bf16 || dtype is F32,
        expr_w::denotes(ref_v, y),
    ensures
        reference_value_defined(dtype, ref_v),
{
    match ref_v {
        Value::Real(n) => {
            ring::quotient::lemma_abs_point(n.x);
            limits::lemma_point_order(abs(n.x), n.mag);
        },
        Value::Completed(_) => {},
        _ => {},
    }
}

/// Prove `reference_finite_storable(dtype, ref_v)`, `quantity::agrees`, and `value_within`
/// for BOTH `Storage::Bf16` and `Storage::F32` when `|y| <= 1real`.
pub proof fn lemma_out_storable_and_within(
    dtype: Storage,
    ref_v: Value,
    y: Cut,
    obs_val: real,
    abs_tol: CoreDy,
    rel_tol: CoreDy,
    scale: ToleranceScale,
)
    requires
        dtype is Bf16 || dtype is F32,
        expr_w::denotes(ref_v, y),
        y.abs().le(Cut::point(1real)),
        real_dy(rel_tol) >= 0real,
        Cut::point(obs_val).sub(y).abs().le(Cut::point(real_dy(abs_tol))),
    ensures
        reference_value_defined(dtype, ref_v),
        reference_finite_storable(dtype, ref_v),
        verimath_model::opspec::value::quantity::agrees(ref_v, Some(y)),
        value_within(&TolerancePolicy::Bounded { abs_tol, rel_tol, scale }, obs_val, ref_v),
{
    lemma2_to64();
    lemma_scale(103);
    lemma_scale(119);
    lemma_scale(128);
    lemma_pow2_adds(9, 119);
    lemma_pow2_adds(25, 103);
    lemma_pow2_unfold(25);
    lemma_pow2_strictly_increases(10, 119);
    lemma_pow2_strictly_increases(20, 103);
    assert(pow2(9) == 512 && pow2(10) == 1024 && pow2(25) == 33_554_432);
    let hi_bf16 = two(128) - two(119);
    let hi_f32 = two(128) - two(103);
    assert(1real < hi_bf16 && 1real < hi_f32) by (nonlinear_arith)
        requires
            two(128) == pow2(128) as real,
            two(119) == pow2(119) as real,
            two(103) == pow2(103) as real,
            pow2(128) == 512 * pow2(119),
            pow2(128) == 33_554_432 * pow2(103),
            pow2(119) > 1024,
            pow2(103) > 1048576,
            hi_bf16 == two(128) - two(119),
            hi_f32 == two(128) - two(103),
    ;
    ring::quotient::lemma_abs(y);
    addition::lemma_neg(y);
    lemma_point(1real);
    lemma_point(-1real);
    assert(y.le(Cut::point(1real)) && y.neg().le(Cut::point(1real)));
    let hi = if dtype is Bf16 {
        hi_bf16
    } else {
        hi_f32
    };
    assert(y.below(hi)) by {
        assert(!Cut::point(1real).above(1real));
        assert(!y.above(1real));
    }
    assert(y.above(-hi)) by {
        assert(!Cut::point(1real).above(1real));
        assert(!y.neg().above(1real));
        addition::lemma_neg_order(y, 1real);
        assert(!y.below(-1real));
        if !y.above(-hi) {
            assert(y.below(-1real));
        }
    }
    assert(verimath_model::rounding::codes::castable(dtype, y));
    match ref_v {
        Value::Real(n) => {
            ring::quotient::lemma_abs_point(n.x);
            limits::lemma_point_order(abs(n.x), 1real);
            assert(dtype.castable(n.x));
        },
        Value::Completed(_) => {},
        _ => {},
    }

    let q = Quantity::read(ref_v)->Some_0;
    let pol = TolerancePolicy::Bounded { abs_tol, rel_tol, scale };
    let sc = if scale is Magnitude {
        q.mag
    } else {
        y.abs()
    };
    assert(sc.wf() && sc.nonnegative()) by {
        if scale is Magnitude {
            lemma_point(0real);
            assert(Cut::point(0real).le(y.abs()));
            assert(Cut::point(0real).le(q.mag));
        }
    }
    lemma_point(real_dy(abs_tol));
    lemma_point(real_dy(rel_tol));
    lemma_point(0real);
    limits::lemma_point_order(0real, real_dy(rel_tol));
    ring::lemma_mul(Cut::point(real_dy(rel_tol)), sc);
    ring::lemma_mul_zero(sc);
    ring::lemma_mul_order(Cut::point(0real), Cut::point(real_dy(rel_tol)), sc);
    let extra = Cut::point(real_dy(rel_tol)).mul(sc);
    addition::lemma_add_zero(Cut::point(real_dy(abs_tol)));
    addition::lemma_add(Cut::point(0real), Cut::point(real_dy(abs_tol)));
    addition::lemma_add(Cut::point(real_dy(abs_tol)), extra);
    addition::lemma_add_order(Cut::point(0real), extra, Cut::point(real_dy(abs_tol)));
    assert(Cut::point(real_dy(abs_tol)).le(Cut::point(real_dy(abs_tol)).add(extra)));
    assert(q.within(&pol, obs_val));
    match ref_v {
        Value::Real(n) => {
            agreement::lemma_policy(&pol, n, obs_val);
        },
        Value::Completed(_) => {},
        _ => {},
    }
}

} // verus!
