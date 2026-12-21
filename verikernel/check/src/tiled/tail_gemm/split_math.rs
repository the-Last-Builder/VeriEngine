//! Prove non-vacuity and totality of both slice products, and relate each
//! row of a dense matrix to the two adjacent K ranges in its view.
use super::expression::*;
use super::grid::*;
use super::plan::*;
use super::round::*;
use super::split_layout::*;
use super::split_read::*;
use super::split_sum;
use crate::tiled::contraction_eval::*;

verus! {

pub proof fn shapes(s: &OpSpec, p: Plan, inp: InputState)
    requires
        dimensions(s, p),
    ensures
        buffer_shape(s, &inp, 0) == input_shape((inp.dims)(0), p.k as int),
        buffer_shape(s, &inp, 1) == input_shape(p.n as int, p.k as int),
        buffer_shape(s, &inp, 2) == seq![2int, (inp.dims)(0), p.n as int],
{
    let m = (inp.dims)(0);
    assert(buffer_shape(s, &inp, 0) =~= input_shape(m, p.k as int));
    assert(buffer_shape(s, &inp, 1) =~= input_shape(p.n as int, p.k as int));
    assert(buffer_shape(s, &inp, 2) =~= seq![2int, m, p.n as int]);
}

proof fn witness(s: &OpSpec, p: Plan)
    requires
        split_spec(s, p),
    ensures
        input_domain_nonempty(s),
{
    let inp = InputState {
        dims: |_: u32| 1int,
        scalar_bits: |_: u32| 1int,
        tensors: |b: u32|
            BitTensor {
                dims: input_shape(
                    if b == 0 {
                        1int
                    } else {
                        p.n as int
                    },
                    p.k as int,
                ),
                defined: true,
                at: |_: Shape| 0int,
            },
    };
    shapes(s, p, inp);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0) && Storage::Bf16.decode(0) == 0real) by (compute);
    vstd::arithmetic::power2::lemma2_to64();
    assert(Storage::U32.finite(1) && Storage::U32.decode(1) == 1real);
    assert(scalar_input_ok(s, &inp, 0));
    assert forall|b: int| 0 <= b < 3 implies #[trigger] buffer_input_ok(s, &inp, b) by {
        let sh = buffer_shape(s, &inp, b);
        assert(b == 0 || b == 1 || b == 2);
        assert forall|i: int| 0 <= i < 3 implies #[trigger] sh[i] > 0 by {
            assert(i == 0 || i == 1 || i == 2);
        }
        assert(positive(sh));
        if b < 2 {
            assert(operand(s, b));
            assert(input_bits_value_ok(Storage::Bf16, 0, s.domain.buffers@[b].value_range));
        }
    }
    assert(domain_assumptions(s, &inp));
    assert(constraints_hold(s, &inp));
}

pub proof fn evaluate(s: &OpSpec, p: Plan, inp: InputState, q: Shape)
    requires
        split_spec(s, p),
        input_valid(s, &inp),
        inside(buffer_shape(s, &inp, 2), q),
    ensures
        reference_value_defined(Storage::F32, out_expr_eval(s, &inp, q)),
        out_expr_eval(s, &inp, q) == Value::Real(factors(inp, q).prefix(0, p.k as int)),
{
    shapes(s, p, inp);
    let e = Evaluation { inp, pos: q, locals: seq![] };
    assert(domain(s, e, p));
    assert(e.eval(s, s.math.outputs@[0].body) == split_sum::prefix(e, p.k as int));
}

pub proof fn valid(s: &OpSpec, p: Plan)
    requires
        split_spec(s, p),
    ensures
        spec_valid(s),
{
    witness(s, p);
    assert forall|inp: InputState|
        domain_assumptions(s, &inp) && constraints_hold(s, &inp) implies outputs_defined(
        s,
        &inp,
    ) by {
        assert(input_valid(s, &inp));
        assert(buffer_input_ok(s, &inp, 2));
        let sh = buffer_shape(s, &inp, 2);
        assert forall|q: Shape| #[trigger] inside(sh, q) implies reference_value_defined(
            Storage::F32,
            eval_expr(s, &inp, q, seq![], &s.math.outputs@[0].body),
        ) by {
            evaluate(s, p, inp, q);
        }
    }
}

} // verus!
