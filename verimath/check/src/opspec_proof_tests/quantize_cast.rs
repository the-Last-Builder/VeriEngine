//! Integer quantization and cast boundary proof tests.
use super::const_out::*;
use super::shared::*;
use crate::model_proofs::number as number_proofs;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::CoreDy;
use vstd::arithmetic::power::lemma_pow0;
use vstd::arithmetic::power2::{lemma2_to64, lemma_pow2, lemma_pow2_unfold, pow2};
use vstd::prelude::*;

verus! {

proof fn lemma_real_dy_zero_exp(v: i128)
    ensures
        real_dy(CoreDy { m: v, e: 0i64 }) == v as real,
{
    lemma_pow2_small();
    let d = CoreDy { m: v, e: 0i64 };
    number_proofs::lemma_dy_to_rat_def(d);
    let r = verimath_model::dy_to_rat(d);
    assert(r.num == (v as int) * (pow2(0) as int));
    assert(r.den == 1nat);
    assert(pow2(0) as int == 1);
    assert(r.num == v as int);
    assert(r.num as real == v as real);
    assert(r.den as real == 1real);
    assert(real_dy(d) == r.num as real / r.den as real);
    assert(r.num as real / r.den as real == v as real);
}

proof fn lemma_real_dy_neg_quarter()
    ensures
        real_dy(CoreDy { m: -1i128, e: -2i64 }) == -0.25real,
{
    lemma_pow2_small();
    let d = CoreDy { m: -1i128, e: -2i64 };
    number_proofs::lemma_dy_to_rat_def(d);
    let r = verimath_model::dy_to_rat(d);
    assert(r.num == -1);
    assert(r.den == 4nat);
    assert(r.num as real == -1real);
    assert(r.den as real == 4real);
    assert(real_dy(d) == r.num as real / r.den as real);
    assert(r.num as real / r.den as real == (-1real) / 4real);
    assert((-1real) / 4real == -0.25real);
}

proof fn lemma_u8_nearest_boundaries()
    ensures
        Storage::U8.nearest_ok(200real),
        Storage::U8.nearest(200real) == 200,
        Storage::U8.nearest_ok(255real),
        Storage::U8.nearest(255real) == 255,
        Storage::U8.nearest_ok(-1real),
        Storage::U8.nearest(-1real) == 0,
        Storage::U8.nearest_candidate(200, 200real),
        Storage::U8.nearest_candidate(255, 255real),
        Storage::U8.nearest_candidate(0, -1real),
        forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 200real) ==> c == 200,
        forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 255real) ==> c == 255,
        forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, -1real) ==> c == 0,
{
    lemma_pow2_small();
    assert(Storage::U8.integer());
    assert(Storage::U8.finite(200));
    assert(Storage::U8.finite(255));
    assert(Storage::U8.finite(0));
    assert(Storage::U8.decode(200) == 200real);
    assert(Storage::U8.decode(255) == 255real);
    assert(Storage::U8.decode(0) == 0real);
    assert(Storage::U8.nearest_candidate(200, 200real));
    assert(Storage::U8.nearest_candidate(255, 255real));
    assert(Storage::U8.nearest_candidate(0, -1real));
    assert forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 200real) implies c == 200 by {
        assert(0 <= c < 256);
        assert(Storage::U8.decode(c) == c as real);
        assert(abs(c as real - 200real) <= 0real);
    }
    assert forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, 255real) implies c == 255 by {
        assert(0 <= c < 256);
        assert(Storage::U8.decode(c) == c as real);
        assert(abs(c as real - 255real) <= 0real);
    }
    assert forall|c: int| #[trigger] Storage::U8.nearest_candidate(c, -1real) implies c == 0 by {
        assert(0 <= c < 256);
        assert(Storage::U8.decode(c) == c as real);
        assert(abs(c as real + 1real) <= 1real);
    }
    assert(Storage::U8.nearest(200real) == 200);
    assert(Storage::U8.nearest(255real) == 255);
    assert(Storage::U8.nearest(-1real) == 0);
    assert(Storage::U8.nearest_ok(200real));
    assert(Storage::U8.nearest_ok(255real));
    assert(Storage::U8.nearest_ok(-1real));
}

proof fn lemma_i32_nearest_zero()
    ensures
        Storage::I32.nearest_ok(-0.25real),
        Storage::I32.nearest(-0.25real) == 0,
        Storage::I32.decode(Storage::I32.nearest(-0.25real)) == 0real,
        Storage::I32.nearest_candidate(0, -0.25real),
        forall|c: int| #[trigger] Storage::I32.nearest_candidate(c, -0.25real) ==> c == 0,
{
    lemma2_to64();
    assert(pow2(31) == 0x80000000);
    assert(pow2(32) == 0x100000000);
    assert(Storage::I32.sign_bit() == 0x80000000);
    assert(Storage::I32.integer());
    assert(Storage::I32.finite(0));
    assert(Storage::I32.decode(0) == 0real);
    assert forall|c: int| Storage::I32.finite(c) implies abs(Storage::I32.decode(0) - (-0.25real))
        <= abs(Storage::I32.decode(c) - (-0.25real)) && (abs(Storage::I32.decode(0) - (-0.25real))
        == abs(Storage::I32.decode(c) - (-0.25real)) && c % 2 == 0 ==> 0int % 2 == 0) by {
        let db = abs(Storage::I32.decode(0) - (-0.25real));
        let dc = abs(Storage::I32.decode(c) - (-0.25real));
        assert(0 <= c < 0x100000000);
        if c >= 0x80000000 {
            assert(Storage::I32.decode(c) == (c - 0x100000000) as real);
            assert(c - 0x100000000 <= -1);
            assert(dc >= 0.75real);
        } else {
            assert(Storage::I32.decode(c) == c as real);
            assert(c >= 0);
            assert(dc >= 0.25real);
        }
    }
    assert(Storage::I32.nearest_candidate(0, -0.25real));
    assert forall|c: int| #[trigger] Storage::I32.nearest_candidate(c, -0.25real) implies c
        == 0 by {
        assert(Storage::I32.finite(c));
        assert(Storage::I32.decode(c) == c as real || Storage::I32.decode(c) == (c
            - 0x100000000) as real);
        if c >= 0x80000000 {
            assert(Storage::I32.decode(c) == (c - 0x100000000) as real);
            assert(c - 0x100000000 <= -1);
            assert(abs(Storage::I32.decode(c) + 0.25real) <= 0.25real);
            assert(false);
        } else {
            assert(Storage::I32.decode(c) == c as real);
            assert(abs(c as real + 0.25real) <= 0.25real);
            assert(c == 0);
        }
    }
    assert(Storage::I32.nearest(-0.25real) == 0);
    assert(Storage::I32.nearest_ok(-0.25real));
}

spec fn result(node: u32) -> ValueId {
    ValueId { node, output: 0 }
}

pub fn check_integer_quantize_cast_boundaries() -> (ok: bool)
    ensures
        ok,
{
    let s = const_out_spec();
    proof {
        let nodes = seq![
            Expr::RealLit { real_val: CoreDy { m: 255, e: 0 } },
            Expr::RealLit { real_val: CoreDy { m: -1i128, e: 0 } },
            Expr::RealLit { real_val: CoreDy { m: -1i128, e: -2i64 } },
            Expr::Quantize { to: Storage::U8, arg: result(0) },
            Expr::Quantize { to: Storage::U8, arg: result(1) },
            Expr::Quantize { to: Storage::I32, arg: result(2) },
            Expr::Cast { to: Storage::U8, arg: result(0) },
            Expr::Cast { to: Storage::U8, arg: result(1) },
            Expr::Cast { to: Storage::I32, arg: result(2) },
        ];
        assert(graph_ordered(nodes));
        lemma_real_dy_zero_exp(255i128);
        lemma_real_dy_zero_exp(-1i128);
        lemma_real_dy_neg_quarter();
        lemma_u8_nearest_boundaries();
        lemma_i32_nearest_zero();
        let inp = no_tensor_input();
        let coords = seq![0int];
        reveal_with_fuel(eval_node, 2);
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(3)) == Value::Int(255));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(4)) == Value::Int(0));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(5)) == Value::Int(0));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(6)) == Value::Real(
            Number { x: 255real, mag: 255real, valid: true },
        ));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(7)) == Value::Real(
            Number { x: 0real, mag: 1real, valid: true },
        ));
        assert(eval_node(&s, nodes, &inp, coords, Seq::empty(), &result(8)) == Value::Real(
            Number { x: 0real, mag: 0.25real, valid: true },
        ));
        assert(reference_value_defined(Storage::U8, Value::Int(255)));
        assert(reference_bits_defined(Storage::U8, Value::Int(255)));
        assert(reference_bits(Storage::U8, Value::Int(255)) == 255);
    }
    true
}

} // verus!
